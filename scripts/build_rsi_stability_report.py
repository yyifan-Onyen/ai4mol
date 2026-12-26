"""Export a separate sensitivity report without editing the original selection or its verdict."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from audit_rsi_poses import graph, maps
from audit_rsi_stability import run
from build_rsi_report import image_for
from rdkit import Chem
from rsi_offline import attach, overlay

from ligand_opt.chemistry import assess, scaffold_query
from ligand_opt.glue_print import launch_chromium
from ligand_opt.models import Task
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def molecule_graph(mol, core):
    _, indices = maps(mol, core)
    if any(set(m) != set(indices[0]) for m in indices):
        raise ValueError("Distinct scaffold embeddings")
    return graph(mol, indices[0])


def collect(source, root, dest):
    spec = read(root / "protocol.json")
    data = read(root / "results.json")
    study = read(source / "results.json")
    task = Task.model_validate(spec["task"])
    core = scaffold_query(task.constraints)
    members = spec["members"]
    selected = sorted(set(members) - {"c0000"})
    if (
        spec["format"] != "abl1-stability-1"
        or data["protocol"] != sha256(root / "protocol.json")
        or data["workers"] != sha256(root / "workers.json")
        or data["n"] != spec["expected"]
        or any(sha256(root / k) != v for k, v in data["artifacts"].items())
        or spec["source"]["lock.json"] != study["locked"]
        or set(selected) != set(data["summary"])
    ):
        raise ValueError("Missing stability proof")
    (ref,) = Chem.SDMolSupplier(str(task.initial_ligand.reference_sdf))
    if Chem.MolToSmiles(ref) != members["c0000"]:
        raise ValueError("Wrong mother ligand")
    reference = molecule_graph(ref, core)
    poses = {}
    rows = []
    with (root / "paired.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            for k in ("baseline", "score", "gain", "baseline_rmsd_A", "candidate_rmsd_A"):
                row[k] = float(row[k]) if row[k] else None
            for k in ("seed", "vina_seed", "effort"):
                row[k] = int(row[k])
            row["passed"] = row["passed"] == "True"
            rows.append(row)
    for mol in Chem.SDMolSupplier(str(root / "poses.sdf")):
        if mol is None or Chem.MolToSmiles(mol) != members[mol.GetProp("cid")]:
            raise ValueError("Pose mismatch")
        key = mol.GetProp("_Name")
        if key in poses:
            raise ValueError("Duplicate pose")
        poses[key] = molecule_graph(mol, core)
    if len(poses) != data["n"] - data["failed"] or len(rows) != data["comparisons"]:
        raise ValueError("Missing measurements")
    roster = {}
    for cid in selected:
        arms = [arm for arm, key in spec["arms"].items() if key == cid]
        locked = [study["summary"][arm] for arm in arms]
        phase = locked[0]
        gains = phase["confirmation_gains"]
        if len(gains) != 7 or any(
            x["confirmation_gains"] != gains or x["selected"] != cid for x in locked
        ):
            raise ValueError("Inconsistent frozen confirmation results")
        info = assess(members[cid], members["c0000"], task.constraints)
        if not info["feasible"]:
            raise ValueError("Invalid prior structure")
        path = source / "effort4" / cid / "best.sdf"
        (mol,) = Chem.SDMolSupplier(str(path), removeHs=False)
        if Chem.MolToSmiles(Chem.RemoveHs(mol)) != members[cid] or not mol.GetConformer().Is3D():
            raise ValueError("Submission does not match effort-4 pose")
        mol.SetProp("_Name", cid + " ABL1 1IEP locked review")
        for key, val in dict(
            candidate_id=cid,
            smiles=members[cid],
            source_pose_sha256=sha256(path),
            selection_sha256=study["locked"],
            status="Computational only",
            protocol_seed=2027,
            exhaustiveness=4,
            effort4_gain_kcal_mol=gains[3],
            checks_passed=sum(v is not None and v >= 0.5 for v in gains),
            all_seven=phase["confirmed"],
        ).items():
            mol.SetProp(key, str(val))
        with Chem.SDWriter(str(dest / (cid + ".sdf"))) as writer:
            writer.write(mol)
        roster[cid] = dict(
            arms=arms,
            smiles=members[cid],
            checks=gains,
            confirmed=phase["confirmed"],
            similarity=info["similarity"],
            properties=info["properties"],
            sha256=sha256(dest / (cid + ".sdf")),
        )
    report = dict(
        format="ligopt-abl1-stability-report-1",
        candidates=roster,
        summary=data["summary"],
        rows=rows,
        api_requests=0,
        expected=spec["expected"],
        failed=data["failed"],
        seeds=spec["seeds"],
        efforts=spec["efforts"],
        primary=spec["primary_effort"],
        protocol=data["protocol"],
        lock=study["locked"],
        source=sha256(root / "results.json"),
    )
    for k in ("paired.csv", "poses.sdf", "protocol.json", "results.json", "workers.json"):
        shutil.copyfile(root / k, dest / k)
    write_json(dest / "analysis.json", report)
    return dict(
        **report,
        reference=reference,
        poses=poses,
        images={cid: image_for(members[cid]) for cid in selected},
    )


def render(out, data):
    from playwright.sync_api import sync_playwright

    html = overlay(Path(__file__).with_name("rsi_stability.html").read_text(), "original,variant")
    entries = list(data["candidates"])
    files = [k + ".sdf" for k in entries]
    anchors = "".join(f'<a href="{n}">{n}</a>' for n in files)
    html = html.replace("<!--CANDIDATES-->", anchors).replace(
        "/*DATA*/",
        json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
    page = out / "index.html"
    page.write_text(html)
    errors = []
    with tempfile.TemporaryDirectory(dir=out.parent) as temp, sync_playwright() as pw:
        browser = launch_chromium(pw)
        parts = []
        try:
            p = browser.new_page(
                offline=True, locale="zh-CN", viewport=dict(width=1280, height=940)
            )
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.goto(page.as_uri())
            for cid in entries:
                p.select_option("#choice", cid)
                p.emulate_media(media="print")
                p.evaluate("document.fonts.ready")
                p.evaluate("Promise.all([...document.images].map(m=>m.decode()))")
                f = Path(temp) / (cid + ".pdf")
                p.pdf(path=f, prefer_css_page_size=True, print_background=True)
                parts.append(f)
                p.emulate_media(media="screen")
        finally:
            browser.close()
        subprocess.run(["pdfunite", *parts, out / "report.pdf"], check=True)
    text = subprocess.check_output(["pdftotext", "-layout", out / "report.pdf", "-"], text=True)
    pages = text.strip().split("\f")
    if (
        errors
        or len(pages) != len(entries)
        or not all(k in p for k, p in zip(entries, pages, strict=True))
    ):
        raise ValueError(f"Invalid PDF or browser errors {len(pages)} {errors}")
    page.write_text(
        attach(html, out, tuple(["report.pdf", "analysis.json", "paired.csv", "poses.sdf", *files]))
    )


def build(source, root, out, workers):
    if out.exists() or out.is_symlink() or out.parent != root.parent:
        raise ValueError("Choose a new sibling folder")
    run("audit", source, root, workers)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "export"
        dest.mkdir()
        data = collect(source, root, dest)
        render(dest, data)
        write_json(dest / "manifest.json", {p.name: sha256(p) for p in sorted(dest.iterdir())})
        dest.rename(out)
    print("VERIFIED", len(data["rows"]), "paired comparisons", len(data["poses"]), "3-D poses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("lineages", "study", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = p.parse_args()
    build(args.lineages.resolve(), args.study.resolve(), args.output.resolve(), args.workers)
