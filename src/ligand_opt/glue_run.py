"""Run the prepared 7U8F/YY1 screen and validate each submitted molecule and model."""

from __future__ import annotations

import csv
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

from rdkit import Chem

from .agent_policy import DEFAULT_ROUNDS
from .glue import CONTROLS, menu_key
from .glue_geometry import THRESHOLDS, pose_metrics, prescreen, read_pose
from .glue_predict import SAMPLES, SEEDS, predict
from .glue_report import render_html, render_pdf
from .glue_validation import CHECKS, validate
from .models import Edit, load_task
from .report import _check_worker
from .utils import sha256, source_sha256, utc_now, write_json

PROTOCOL = {
    "version": "crbn-yy1-2",
    "review": CHECKS,
    "seeds": SEEDS,
    "samples_per_seed": SAMPLES,
    "prescreen_seed": SEEDS[0],
    "fixed_pose": {"min_passes": 2, "max_added_overlap_A": 0.6, "method": "UFF"},
    "contact_A": 4.0,
    "sensitivity_A": [3.5, 4.5],
    "min_contacts_per_seed": 2,
    "geometry": {
        "stereo": True,
        "bond_length_A": [1.0, 2.1],
        "min_protein_ligand_A": 2.0,
        "min_retained_CRBN_pocket_residues": 6,
        "max_anchor_rmsd_A": 2.0,
        "max_added_overlap_A": 0.6,
    },
    "ranking": "Worst seed, total valid contacts, 3.5 A count, median anchor RMSD, name",
    "interpretation": "Geometric recurrence only. Vina scores are separate binary diagnostics.",
}


def verified_inputs(data):
    folder = data / "prepared"
    if not (folder / "inputs.json").is_file():
        raise ValueError("Missing fixed inputs. Run ligopt prepare-glue first")
    info = json.loads((folder / "inputs.json").read_text())
    for name, digest in info["sha256"].items():
        if digest != sha256(folder / name):
            raise ValueError(f"Changed input {name}")
    for chain in ("A", "T"):
        if info["msa"][chain]["sha256"] != sha256(data / f"raw/msa/{chain}.csv"):
            raise ValueError(f"Changed MSA for {chain}")
    return info


def checked_panel(panel, menu, info):
    """Read successful *tool evaluations*. A proposal or a score alone is insufficient."""
    summary = json.loads((panel / "summary.json").read_text())
    if summary["status"] != "completed" or summary["task_id"] != "crbn_7u8f_lwk":
        raise ValueError("Need a completed 7U8F harness run")
    protocol = json.loads((panel / "protocol.json").read_text())
    task = protocol["task"]
    if (
        task["task_id"] != summary["task_id"]
        or task["initial_ligand"]["smiles"] != info["smiles"]
        or protocol["receptor_sha256"] != info["sha256"]["prepared_A.pdbqt"]
        or protocol["reference_sha256"] != info["sha256"]["lwk.sdf"]
    ):
        raise ValueError("Harness receptor or reference differs from the prepared inputs")

    scores = {}

    def verified_score(cid, smiles, score):
        _check_worker(panel / "candidates", cid, task, protocol["seed"], smiles, score)
        scores[cid] = score

    verified_score("c0000", info["smiles"], summary["initial_score"])
    by_smiles = {r["smiles"]: r for r in menu if r["allowed"]}
    log = [json.loads(line) for line in (panel / "tool_calls.jsonl").read_text().splitlines()]
    counts = Counter(x["tool"] for x in log)
    if (
        counts != summary["tool_calls_by_name"]
        or len(log) != summary["tool_calls"]
        or [x["index"] for x in log] != list(range(1, len(log) + 1))
    ):
        raise ValueError("Tool ledger mismatch")
    pending, evaluated = {}, {}
    for call in log:
        result = call["result"]
        if "error" in result:
            continue
        args = call["arguments"]
        if call["tool"] == "edit_ligand":
            if args["parent_id"] != "c0000" or pending or result.get("unattempted_edits"):
                raise ValueError("Unexpected parent or incomplete edit batch")
            for edit, row in zip(args["edits"], result["candidates"], strict=True):
                if row["status"] == "pending":
                    cid = row["candidate_id"]
                    if (
                        not re.fullmatch(r"c[0-9]{4}", cid)
                        or cid == "c0000"
                        or cid in pending
                        or cid in evaluated
                    ):
                        raise ValueError("Invalid pending candidate ID")
                    approved = by_smiles.get(row["smiles"])
                    if (
                        not approved
                        or edit != row["edit"]
                        or menu_key(Edit.model_validate(edit))
                        != menu_key(Edit.model_validate(approved["edit"]))
                        or row["smiles"] in pending.values()
                        or approved in evaluated.values()
                    ):
                        raise ValueError("Unapproved or repeated edit")
                    pending[cid] = row["smiles"]
        elif call["tool"] == "evaluate_candidate" and result["status"] == "ok":
            cid = result["candidate_id"]
            if cid in evaluated or cid == "c0000" or cid != args["candidate_id"]:
                raise ValueError("Repeated or inconsistent evaluation")
            smi = result["smiles"]
            if (
                pending.pop(cid, None) != smi
                or smi not in by_smiles
                or not result["feasible"]
                or result["parent_smiles"] != info["smiles"]
            ):
                raise ValueError("Unapproved or unevaluated proposal")
            verified_score(cid, smi, result["score"])
            evaluated[cid] = by_smiles[smi]
        elif call["tool"] == "submit_candidate" and call is not log[-1]:
            raise ValueError("Premature submission in panel ledger")
    selected = summary["selected_candidate_id"]
    if (
        not evaluated
        or pending
        or log[-1]["tool"] != "submit_candidate"
        or log[-1]["arguments"]["candidate_id"] != selected
        or log[-1]["result"]["submitted"]["candidate_id"] != selected
        or scores.get(selected) != summary["best_score"]
        or (task["codex"]["failure_credit"] and min(scores.values()) != summary["best_score"])
        or log[-1]["result"]["submitted"]["score"] != summary["best_score"]
    ):
        raise ValueError("Incomplete edit/evaluate/submit cycle")
    base = {"name": "LWK", "site": None, "smiles": info["smiles"]}
    if log[-1]["result"]["submitted"]["smiles"] != evaluated.get(selected, base)["smiles"]:
        raise ValueError("Submitted structure does not match its evaluation")
    return summary, {"c0000": base, **evaluated}


def aggregate(cid, proposal, samples):
    if set(samples) != set(SEEDS) or any(len(samples[k]) != SAMPLES for k in SEEDS):
        raise ValueError("Both seed groups must be complete")
    flat = [r for k in SEEDS for r in samples[k]]
    raw = [sum(r["added_within_A"]["4.0"] for r in samples[k]) for k in SEEDS]
    counts = {
        str(d): [
            sum(r["geometry_ok"] and r["added_within_A"][str(d)] for r in samples[k]) for k in SEEDS
        ]
        for d in THRESHOLDS
    }
    is_parent = proposal["site"] is None
    residues = Counter(i for r in flat for i in r["added_YY1_4A"])
    return dict(
        candidate_id=cid,
        name=proposal["name"],
        smiles=proposal["smiles"],
        panel="parent" if is_parent else "slide" if proposal["name"] in CONTROLS else "extension",
        valid_poses=sum(r["geometry_ok"] for r in flat),
        poses_with_YY1=sum(bool(r["yy1_4A"]) for r in flat),
        raw_4A=None if is_parent else raw,
        contacts=None if is_parent else counts,
        passed=None if is_parent else min(counts["4.0"]) >= PROTOCOL["min_contacts_per_seed"],
        median_added_A=(
            None if is_parent else round(median(r["added_closest"]["distance_A"] for r in flat), 4)
        ),
        median_anchor_rmsd_A=round(median(r["anchor_rmsd_A"] for r in flat), 4),
        median_protein_iptm=round(median(r["protein_iptm"] for r in flat), 4),
        added_YY1_residue_counts=dict(residues.most_common()),
    )


def priority(row):
    counts = row["contacts"]
    return (
        -min(counts["4.0"]),
        -sum(counts["4.0"]),
        -sum(counts["3.5"]),
        row["median_anchor_rmsd_A"],
        row["name"],
    )


def select(rows):
    if any(sum(p["geometry_ok"] for p in group) < 2 for group in rows[0]["samples"].values()):
        raise ValueError("Parent geometry failed. Do not rank against this control")
    return sorted((r for r in rows if r["passed"]), key=priority)


def write_results(output, rows, summary):
    ranked = select(rows)
    by_id = {r["candidate_id"]: r for r in ranked}
    table = []
    for r in rows:
        compact = {k: v for k, v in r.items() if k not in {"samples", "paths", "contacts"}}
        compact["rank"] = list(by_id).index(r["candidate_id"]) + 1 if r["passed"] else None
        for threshold in THRESHOLDS:
            for idx, seed in enumerate(SEEDS):
                value = r["contacts"][str(threshold)][idx] if r["contacts"] else None
                compact[f"valid_{threshold}A_seed_{seed}"] = value
        table.append(compact)
    with (output / "candidates.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        for row in table:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )
    result = dict(
        status="completed",
        protocol=PROTOCOL["version"],
        experiment=False,
        panel_method=summary["method"],
        tool_calls_by_name=summary["tool_calls_by_name"],
        tool_errors=summary["tool_errors"],
        binary_submitted=summary["selected_candidate_id"],
        binary_score=summary["best_score"],
        ternary_selected=ranked[0]["candidate_id"] if ranked else None,
        passed=list(by_id),
        structures=sum(len(g) for r in rows for g in r["samples"].values()),
        candidates=table,
    )
    write_json(output / "primary.json", result)
    return result


def plan_review(root: Path, panel: Path) -> dict:
    """Inventory a saved panel without starting an API call, predictor or docking worker."""
    from . import glue_openfold
    from .glue_predict import cached_prediction
    from .glue_validation import BINARY_SEEDS, HOLDOUT
    from .molecular_audit import audit_search

    root, panel = root.resolve(), panel.resolve()
    data, cache = root / "datasets/crbn_yy1", root / "datasets/boltz/prepared"
    info = verified_inputs(data)
    menu = json.loads((panel / "prescreen.json").read_text())
    summary, proposals = checked_panel(panel, menu, info)
    proof = audit_search(panel)
    work = data / "prepared"
    jobs = []
    parent_check = False
    for cid, row in proposals.items():
        for seed in (*SEEDS, HOLDOUT):
            store = work / ("holdout" if seed == HOLDOUT else "predictions")
            cached = cached_prediction(data, row["smiles"], seed, cache, store)
            if cid == "c0000" and seed == SEEDS[0] and cached:
                poses = [
                    read_pose(f, info, info["smiles"])
                    for f in sorted(cached.glob("complex_model_*.cif"))
                ]
                if len(poses) != SAMPLES or prescreen(load_task(work / "task.yaml"), poses) != menu:
                    raise ValueError("Panel differs from the current parent pre-screen")
                parent_check = True
            jobs.append(dict(candidate=cid, name=row["name"], seed=seed, cached=bool(cached)))
    rows = [dict(candidate_id=cid, smiles=row["smiles"]) for cid, row in proposals.items()]
    of = glue_openfold.cached_predictions(root, info, rows)
    return dict(
        format="glue-review-plan-1",
        api_requests=0,
        tool_sha256=proof["tool_calls_sha256"],
        selected=summary["selected_candidate_id"],
        prescreen_verified=parent_check,
        boltz2=dict(
            jobs=jobs,
            models=len(jobs) * SAMPLES,
            missing_models=sum(not job["cached"] for job in jobs) * SAMPLES,
        ),
        openfold3=dict(
            cached=of,
            models=len(of) * glue_openfold.SAMPLES,
            missing_models=sum(not v for v in of.values()) * glue_openfold.SAMPLES,
        ),
        local_checks=len(rows) * len(SEEDS) * SAMPLES,
        binary_dockings=2 * len(BINARY_SEEDS) if summary["selected_candidate_id"] != "c0000" else 0,
    )


def run_glue(root: Path, output: Path | None = None, *, model=None, panel=None, progress=None,
             rounds=DEFAULT_ROUNDS, budget=10, fresh_budget=2):
    if model and panel:
        raise ValueError("Choose either a new OpenAI run or a saved panel")
    if model:
        from .openai_api import api_key, require_agent_model

        require_agent_model(model)
        api_key()
    root = root.resolve()
    data, cache = root / "datasets/crbn_yy1", root / "datasets/boltz/prepared"
    info = verified_inputs(data)
    if panel is None:
        from .ternary_tools import prepared_task

        return prepared_task(root, output, info, model=model, progress=progress,
                              rounds=rounds, budget=budget, fresh_budget=fresh_budget)
    inputs = data / "prepared"
    task = load_task(inputs / "task.yaml")
    if output is None:
        (root / "runs").mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="glue_", dir=root / "runs"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Provide an empty output directory")
    # A resumed panel may have been proposed with a different version of the
    # harness. Preserve the exact review code independently of the proposal.
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    review_source = source_sha256(snapshot)
    if review_source != source_sha256():
        raise ValueError("Review source changed during capture")
    write_json(
        output / "protocol.json",
        {
            **PROTOCOL,
            "started": utc_now(),
            "input_hash": sha256(inputs / "inputs.json"),
            "source": review_source,
            "review_source": snapshot.name,
        },
    )
    shutil.copyfile(inputs / "inputs.json", output / "inputs.json")
    work = inputs / "predictions"

    def stage(stage_id, **fields):
        with (output / "stages.jsonl").open("a") as f:
            f.write(json.dumps({"stage": stage_id, "time": utc_now(), **fields}) + "\n")
        if progress:
            progress(stage_id, fields)

    stage("parent")
    initial = {seed: predict(data, info["smiles"], seed, cache, work) for seed in SEEDS}
    stage("prescreen")
    poses = [
        read_pose(f, info, info["smiles"])
        for f in sorted(initial[SEEDS[0]].glob("complex_model_*.cif"))
    ]
    menu = prescreen(task, poses)
    write_json(output / "prescreen.json", menu)
    stage("molecular_panel", eligible=sum(r["allowed"] for r in menu))
    summary, proposals = checked_panel(panel, menu, info)
    write_json(
        output / "panel_source.json",
        {
            "path": str(panel.resolve()),
            "sha256": {
                name: sha256(panel / name)
                for name in ("tool_calls.jsonl", "summary.json", "protocol.json")
            },
        },
    )
    rows = []
    with Chem.SDWriter(str(output / "candidates.sdf")) as writer:
        for cid, p in proposals.items():
            samples, paths = {}, {}
            for seed in SEEDS:
                stage("ternary", candidate_id=cid, name=p["name"], seed=seed)
                pred = (
                    initial[seed]
                    if cid == "c0000"
                    else predict(data, p["smiles"], seed, cache, work)
                )
                paths[seed] = str(pred)
                files = sorted(pred.glob("complex_model_*.cif"))
                samples[seed] = [pose_metrics(f, data, info, p["smiles"], p["site"]) for f in files]
            row = aggregate(cid, p, samples)
            score = json.loads((panel / "candidates" / cid / "docking.json").read_text())
            row.update(samples=samples, paths=paths, binary_vina=score["score"])
            site = p["site"]
            row.update(
                site=site,
                parent_ccd_atom=info["atom_names"][site - 1] if site else None,
                representative_seed=None,
                representative_model=None,
            )
            # Prefer seed 17 and the first valid model. Do not select on YY1 contact.
            rep = next(((s, r) for s in SEEDS for r in samples[s] if r["geometry_ok"]), None)
            if rep:
                rep_seed, sample = rep
                row.update(representative_seed=rep_seed, representative_model=sample["model"])
                cif = Path(paths[rep_seed]) / sample["model"]
                mol, *_ = read_pose(cif, info, p["smiles"])
                mol.SetProp("_Name", f"{cid} {p['name']}")
                mol.SetProp("SMILES", p["smiles"])
                mol.SetProp("InChIKey", Chem.MolToInchiKey(mol))
                mol.SetProp("candidate_id", cid)
                mol.SetProp("source", f"Boltz-2 prediction seed {rep_seed} {cif.name}")
                mol.SetProp("geometry_screen", "parent" if cid == "c0000" else str(row["passed"]))
                if site:
                    mol.SetIntProp("parent_site_1based", site)
                    mol.SetProp("parent_ccd_atom", row["parent_ccd_atom"])
                    for seed, number in zip(SEEDS, row["contacts"]["4.0"], strict=True):
                        mol.SetIntProp(f"valid_4A_seed_{seed}", number)
                writer.write(mol)
                with Chem.SDWriter(str(output / f"{cid}.sdf")) as single:
                    single.write(mol)
                shutil.copyfile(cif, output / f"{cid}.cif")
            rows.append(row)
            write_json(output / "metrics" / f"{cid}.json", row)
            stage("assessed", candidate_id=cid, name=p["name"], passed=row["passed"])
    result = write_results(output, rows, summary)
    result["execution"] = "已核验历史编辑记录"
    validate(root, info, task, panel, rows, result, output, stage)
    stage("report_html")
    render_html(root, info, rows, result, output)
    stage("report_pdf")
    render_pdf(root, output)
    names = ["report.html", "CRBN_YY1.pdf", "comparison.csv", "review.json",
             "candidates.csv", "candidates.sdf"]
    for row in rows:
        if row["valid_poses"]:
            names.extend(row["candidate_id"] + suffix for suffix in (".sdf", ".cif"))
    if result["passed"]:
        names.append("shortlist.sdf")
    result["artifacts"] = {name: sha256(output / name) for name in names}
    write_json(output / "results.json", result)
    stage(
        "completed",
        selected=result["ternary_selected"],
        recommended=result["review"]["recommended"],
    )
    return {"output_directory": str(output), **result}
