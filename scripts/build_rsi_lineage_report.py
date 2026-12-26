"""Replay the completed ABL1 parent/ranker experiment and export a portable research record."""

from __future__ import annotations

import argparse
import base64
import fcntl
import json
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from audit_rsi_poses import deviation, load_pose
from build_rsi_report import save_csv
from learn_rsi_lineages import ARMS, PARENTS, WAVES, WIDTH, run
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from refine_rsi_abl1 import REVIEW, SCREEN, STAGES
from rsi_offline import attach

from ligand_opt.chemistry import canonical, scaffold_query
from ligand_opt.evidence import Evidence
from ligand_opt.glue_print import launch_chromium
from ligand_opt.models import Task
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json

ATTACHMENTS = (
    "report.pdf",
    "proposals.csv",
    "measurements.csv",
    "children.sdf",
    "all_poses.sdf",
    "analysis.json",
    "traces.zip",
)
FIELDS = [
    "cid",
    "stage",
    "seed",
    "exhaustiveness",
    "vina_seed",
    "status",
    "score",
    "baseline",
    "gain",
    "core_rmsd_A",
    "meets_minimum",
    "cache_hit",
    "request_sha256",
    "result_sha256",
    "pose_sha256",
    "key",
]


def audit_poses(root, poses):
    if poses.is_symlink() or (poses / "manifest.json").is_symlink():
        raise ValueError("Expected a local pose folder")
    manifest = read(poses / "manifest.json")
    if set(manifest) != {"index.html", "poses.sdf", "poses.csv", "analysis.json"} or any(
        (poses / k).is_symlink() or sha256(poses / k) != h for k, h in manifest.items()
    ):
        raise ValueError("Invalid pose bundle")
    meta = read(poses / "analysis.json")
    if meta["source"] != {
        n: sha256(root / n)
        for n in ("protocol.json", "results.json", "new_children.csv", "workers.json")
    }:
        raise ValueError("Unbound pose diagnostics")
    return meta


def ledger(root, dest, members, task):
    scaffold = scaffold_query(task.constraints)
    _, ref, _ = load_pose(task.initial_ligand.reference_sdf, members["c0000"], scaffold)
    records = read(root / "workers.json")
    rows = []
    files = {}
    for record in records:
        cid, stage = record["candidate"], record["stage"]
        path = root / stage / cid
        if (cid, stage) in files or cid not in members:
            raise ValueError("Duplicate or unknown measurement")
        files[cid, stage] = path
    data = {k: read(p / "docking.json") for k, p in files.items()}
    n = 0
    with Chem.SDWriter(str(dest / "all_poses.sdf")) as writer:
        for record in records:
            cid, stage = record["candidate"], record["stage"]
            seed, effort = STAGES[stage]
            path = files[cid, stage]
            request = read(path / "request.json")
            item = data[cid, stage]
            if (
                record["request_sha256"] != sha256(path / "request.json")
                or record["result_sha256"] != sha256(path / "docking.json")
                or record["status"] != item["status"]
                or request["smiles"] != members[cid]
                or request["seed"] != seed % 2147483646 + 1
                or request["task"]["docking"]["exhaustiveness"] != effort
            ):
                raise ValueError("Unexpected raw docking metadata")
            base = data["c0000", stage]["score"]
            score = item["score"] if item["status"] == "ok" else None
            gain = base - score if score is not None else None
            pose_hash = rmsd = None
            if score is not None:
                pose = path / "best.sdf"
                pose_hash = sha256(pose)
                mol, xyz, _ = load_pose(pose, members[cid], scaffold)
                rmsd = deviation(xyz, ref)
                mol.SetDoubleProp("core_rmsd_A", rmsd)
                mol.SetProp("_Name", f"{cid}_{stage}")
                for k, v in [
                    ("cid", cid),
                    ("stage", stage),
                    ("pose_sha256", pose_hash),
                    ("result_sha256", record["result_sha256"]),
                ]:
                    mol.SetProp(k, v)
                mol.SetIntProp("seed", seed)
                mol.SetIntProp("vina_seed", request["seed"])
                mol.SetIntProp("exhaustiveness", effort)
                mol.SetDoubleProp("gain_kcal_mol", gain)
                writer.write(mol)
                n += 1
            rows.append(
                dict(
                    cid=cid,
                    stage=stage,
                    seed=seed,
                    exhaustiveness=effort,
                    vina_seed=request["seed"],
                    status=item["status"],
                    score=score,
                    baseline=base,
                    gain=gain,
                    meets_minimum=None if gain is None or cid == "c0000" else gain >= 0.5,
                    cache_hit=record["cache_hit"],
                    request_sha256=record["request_sha256"],
                    result_sha256=record["result_sha256"],
                    pose_sha256=pose_hash,
                    core_rmsd_A=rmsd,
                    key=record["key"],
                )
            )
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate worker key")
    save_csv(dest / "measurements.csv", rows, FIELDS)
    return rows, n


def batches(root):
    waves = []
    proposals = []
    for wave in range(1, WAVES + 1):
        file = root / f"wave{wave}-plan.json"
        plans = read(file)["plans"]
        record = read(root / f"wave{wave}-results.json")
        if record["plan"] != sha256(file):
            raise ValueError("Unbound results")
        for arm, (reparent, refit) in ARMS.items():
            plan = plans[arm]
            state = plan["model"]
            items = record["observations"][arm]
            if (
                len(items) != PARENTS * WIDTH
                or len(items) != len(plan["edits"])
                or state["n"] != 205 + ((wave - 1) * PARENTS * WIDTH if refit else 0)
            ):
                raise ValueError("Wrong wave size or model inputs")
            for i, (r, offer) in enumerate(zip(items, plan["edits"], strict=True), 1):
                if not all(r[k] == v for k, v in offer.items()) or r["wave"] != wave:
                    raise ValueError("Proposed edit changed after scoring")
                proposals.append(dict(arm=arm, slot=i, **r))
            complete = [r for r in items if None not in r["gains"]]
            waves.append(
                dict(
                    arm=arm,
                    wave=wave,
                    labelled=state["labelled"],
                    n=state["n"],
                    policy=state["sha256"],
                    reparent=reparent,
                    refit=refit,
                    parents=[r["parent_id"] for r in plan["offers"]],
                    dual=sum(r["dual"] for r in items),
                    first=sum(r["gains"][0] >= 0.5 for r in complete),
                    high=max((min(r["gains"]) for r in complete), default=None),
                    depth=max(r["depth"] for r in items),
                )
            )
    return waves, proposals


def assay_context(folder, task, members):
    """Look up a frozen training partition only after the decisions and confirmations are sealed."""
    if folder is None:
        return None
    proto = read(folder / "protocol.json")
    path = folder / "assay_evidence.json"
    original = Task.model_validate(proto["task"])
    if (
        sha256(path) != proto["assay_evidence_sha256"]
        or sha256(task.target.receptor_pdbqt) != proto["receptor_sha256"]
        or sha256(task.initial_ligand.reference_sdf) != proto["reference_sha256"]
        or canonical(original.initial_ligand.smiles) != members["c0000"]
    ):
        raise ValueError("Unbound assay source or receptor")
    local = Evidence(original)
    train = local.assays
    if (
        not train
        or train != read(path)
        or train["split"] != "train"
        or train["uniprot"] != "P00520"
    ):
        raise ValueError("Expected the frozen mouse ABL1 training rows")
    records = {}
    for cid, smiles in members.items():
        hit = local.search(dict(candidate_id=cid, smiles=smiles), 1, 0)["hits"][0]
        records[cid] = dict(
            exact_rows=[item["source_row"] for item in train["rows"] if item["smiles"] == smiles],
            nearest_row=hit["source_row"],
            similarity=hit["similarity"],
        )
    return dict(
        records=records,
        split="train",
        uniprot=train["uniprot"],
        rows=len(train["rows"]),
        target_id=train["target_id"],
        sha256=sha256(path),
        scope="Canonical SMILES only. A neighbor is not a measurement of the proposed edit.",
    )


def collect(root, poses, dest, evidence=None):
    report = read(root / "results.json")
    protocol = read(root / "protocol.json")
    lock = read(root / "lock.json")
    if (
        protocol["format"] != "abl1-lineage-1"
        or protocol["api_requests"] != 0
        or report["api_requests"] != 0
    ):
        raise ValueError("Expected a local ABL1 lineage study")
    meta = audit_poses(root, poses)
    waves, proposals = batches(root)
    members = {r["cid"]: r["smiles"] for r in meta["rows"]}
    if (
        len(members) != report["new_children"] + 1
        or members.keys() != ({"c0000"} | {r["cid"] for r in proposals})
        or len(proposals) != report["logical_proposals"]
        or any(members[r["cid"]] != r["smiles"] for r in proposals)
    ):
        raise ValueError("Changed candidate collection")
    actions = {}
    for arm in ARMS:
        obs = [r for r in proposals if r["arm"] == arm]
        if len({r["smiles"] for r in obs}) != len(obs):
            raise ValueError("Repeated action in one arm")
        choice = report["summary"][arm]
        if (
            choice["dual"] != sum(r["dual"] for r in obs)
            or choice["selected"] != lock[arm]["selected"]
        ):
            raise ValueError("Unbound selection")
        actions[arm] = dict(
            **choice,
            first=sum(r["gains"][0] >= 0.5 for r in obs),
            new_parents=len({r["parent_id"] for r in obs if r["depth"] > 1}),
            changed=sum(r["depth"] > 1 for r in obs),
            best=max(min(r["gains"]) for r in obs),
        )
    task = Task.model_validate(protocol["task"])
    measures, n = ledger(root, dest, members, task)
    by_id = defaultdict(dict)
    for r in measures:
        by_id[r["cid"]][r["stage"]] = r
    for pose in meta["rows"]:
        for stage, (seed, _) in SCREEN.items():
            job = by_id[pose["cid"]][stage]
            if (
                job["core_rmsd_A"] != pose[f"rmsd_{seed}_A"]
                or job["pose_sha256"] != pose[f"pose_sha256_{seed}"]
            ):
                raise ValueError("Pose table does not match archived workers")
    chosen = {r["selected"] for r in actions.values()} - {"c0000"}
    for cid, row in by_id.items():
        if set(row).intersection(REVIEW) and cid != "c0000" and cid not in chosen:
            raise ValueError("Unselected structure used for confirmation")
    for r in proposals:
        if [by_id[r["cid"]][k]["gain"] for k in SCREEN] != r["gains"]:
            raise ValueError("Raw gain mismatch")
    shutil.copyfile(root / "new_children.csv", dest / "proposals.csv")
    shutil.copyfile(root / "new_children.sdf", dest / "children.sdf")
    (dest / "poses").mkdir()
    for name in ("index.html", "poses.csv", "poses.sdf", "analysis.json", "manifest.json"):
        shutil.copyfile(poses / name, dest / "poses" / name)
    audit_poses(root, dest / "poses")
    with zipfile.ZipFile(dest / "traces.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(root.glob("*.json")):
            if (
                f.name
                in {
                    "protocol.json",
                    "workers.json",
                    "results.json",
                    "reviews.json",
                    "lock.json",
                    "tiebreak.json",
                }
                or f.name in lock["inputs"]
            ):
                z.write(f, f.name)
    geometry = {r["cid"]: r["pair_rmsd_A"] for r in meta["rows"]}
    return dict(
        format="abl1-lineage-report-1",
        study=sha256(root / "protocol.json"),
        inputs=protocol["source"],
        lock=sha256(root / "lock.json"),
        stages=protocol["stages"],
        summary=actions,
        selected_ids=sorted(chosen),
        arms=list(ARMS),
        waves=waves,
        rows=proposals,
        unique=report["new_children"],
        measures=measures,
        poses=n,
        dual=len({r["cid"] for r in proposals if r["dual"]}),
        fresh=sum(not row["cache_hit"] for row in measures),
        failed=report["failed"],
        api_requests=0,
        geometry=geometry,
        assays=assay_context(evidence, task, members),
        source=sha256(root / "results.json"),
    )


def aligned_pair(row):
    """Lock the parent's 2-D depiction and highlight the exact recorded attachment site."""
    parent = Chem.MolFromSmiles(row["parent_smiles"])
    child = Chem.MolFromSmiles(row["smiles"])
    site = row["edit"]["atom_index"]
    for mapping in child.GetSubstructMatches(parent, uniquify=False, useChirality=True):
        new = set(range(child.GetNumAtoms())) - set(mapping)
        border = {
            a.GetIdx()
            for i in new
            for a in child.GetAtomWithIdx(i).GetNeighbors()
            if a.GetIdx() not in new
        }
        if border == {mapping[site]}:
            break
    else:
        raise ValueError("Cannot verify a single attachment at the recorded index")
    rdDepictor.Compute2DCoords(parent)
    rdDepictor.GenerateDepictionMatching2DStructure(child, parent, list(enumerate(mapping)))

    def depict(mol, highlights):
        draw = rdMolDraw2D.MolDraw2DCairo(650, 326)
        options = draw.drawOptions()
        options.padding = 0.06
        options.minFontSize = 13
        options.maxFontSize = 25
        options.bondLineWidth = 2.1
        draw.DrawMolecule(
            mol,
            highlightAtoms=sorted(highlights),
            highlightAtomColors=highlights,
            highlightBonds=[],
        )
        draw.FinishDrawing()
        return "data:image/png;base64," + base64.b64encode(draw.GetDrawingText()).decode()

    yellow = (1.0, 0.79, 0.29)
    teal = (0.37, 0.88, 0.75)
    return [
        depict(parent, {site: yellow}),
        depict(child, {mapping[site]: yellow, **{i: teal for i in new}}),
    ]


def render(dest, data):
    from playwright.sync_api import sync_playwright

    images = {}
    for row in data["rows"]:
        key = f"{row['parent_id']}-{row['cid']}-{row['edit']['atom_index']}"
        if key not in images:
            images[key] = aligned_pair(row)
    inline = json.dumps(
        dict(**data, images=images), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("rsi_lineages.html").read_text().replace("/*DATA*/", inline)
    index = dest / "index.html"
    index.write_text(html)
    errors = []
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(offline=True, locale="zh-CN")
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(index.as_uri())
            page.wait_for_selector("#comparison tbody tr", timeout=10000)
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            page.evaluate("Promise.all(Array.from(document.images,i=>i.decode()))")
            page.pdf(
                path=str(dest / "report.pdf"), prefer_css_page_size=True, print_background=True
            )
        finally:
            browser.close()
    text = subprocess.check_output(["pdftotext", "-layout", dest / "report.pdf", "-"], text=True)
    if errors or len(text.strip().split("\f")) != 2:
        raise ValueError(f"Invalid print output {errors}")
    index.write_text(attach(html, dest, ATTACHMENTS))


def build(source, root, poses, out, workers, evidence=None):
    if out.exists() or out.is_symlink() or out.parent != root.parent or out in (source, poses):
        raise ValueError("Use a new report directory next to the finished run")
    with (root / ".lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run("audit", source, root, workers)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "export"
            dest.mkdir()
            data = collect(root, poses, dest, evidence)
            write_json(dest / "analysis.json", data)
            render(dest, data)
            write_json(
                dest / "manifest.json",
                {
                    str(f.relative_to(dest)): sha256(f)
                    for f in sorted(dest.rglob("*"))
                    if f.is_file()
                },
            )
            dest.rename(out)
    print("VERIFIED", data["unique"], "new molecules", data["poses"], "poses", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("refine", "run", "poses", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument(
        "--evidence", type=Path, help="Optional completed 1IEP run with train-only assays"
    )
    options = parser.parse_args()
    build(
        options.refine.resolve(),
        options.run.resolve(),
        options.poses.resolve(),
        options.output.resolve(),
        options.workers,
        options.evidence,
    )
