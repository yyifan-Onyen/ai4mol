"""Paired ABL1 illustration using the original iterative funnel. Never used for promotion."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem
from run_rsi_study import fingerprints, freeze

from ligand_opt.assessments import candidate_assay
from ligand_opt.design import run_design
from ligand_opt.design_audit import trajectory_index
from ligand_opt.design_tools import bind_design_evidence
from ligand_opt.edit_policy import load_policy
from ligand_opt.funnel import plan
from ligand_opt.models import Task
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_study import lines, read
from ligand_opt.target_input import prepared
from ligand_opt.utils import sha256, source_sha256, versions
from ligand_opt.workflow_replay import verify_submission

SEEDS = dict(
    candidates=2026, selection=2030, trial_1=2027, trial_2=2028, trial_3=2029, effort4=2027
)


def check_arm(root, folder, arm, protocol, engine):
    index = trajectory_index(folder)
    design = read(folder / "design.json")
    report = design["report"]
    run = folder / "run"
    search = read(run / "protocol.json")
    summary = read(run / "summary.json")
    task = Task.model_validate(search["task"])
    funnel = report["funnel"]
    selected = index["selected"]
    comparisons = {"c0000", selected}
    actual_policy = funnel.get("edit_policy_sha256")
    if (
        read(folder / "trajectory_index.json") != index
        or read(folder / "report.json") != report
        or search["source_sha256"] != protocol["engine"]
        or search["receptor_sha256"] != protocol["assets"]["receptor"]
        or search["reference_sha256"] != protocol["assets"]["reference"]
        or task.target.pdb_id != "1IEP"
        or task.target.uniprot_id != "P00520"
        or sha256(task.target.assays) != protocol["assays"]
        or sha256(task.target.references) != protocol["references"]
        or task.min_improvement != protocol["threshold"]
        or task.docking.exhaustiveness != 2
        or summary["tool_errors"]
        or summary["api_usage"]["requests"]
        or summary["operations"]["cached_evaluations"]
        or report["seed"] != 2026
        or len(funnel["rounds"]) != 3
        or any(funnel[k] != v for k, v in protocol["pool"].items())
        or actual_policy != protocol["arms"][arm]
        or index["actor"] != "local_policy"
        or report["method"] != "iterative"
    ):
        raise ValueError(f"Protocol or inputs changed for {arm}")
    records = {r["candidate_id"]: r for r in lines(run / "trajectory.jsonl")}
    candidates = {c["id"]: c for c in design["candidates"]}
    if set(candidates) != {k for k, r in records.items() if r["status"] == "ok" and r["feasible"]}:
        raise ValueError("Wrong exported design population")
    for cid, row in candidates.items():
        if (
            row["sdf"] != (run / "candidates" / cid / "best.sdf").read_text()
            or row["smiles"] != records[cid]["smiles"]
            or row["score"] != records[cid]["score"]
            or row["parent"] != records[cid].get("parent_id")
        ):
            raise ValueError("Design candidate identity changed")
    stages = dict(
        candidates={"c0000", *[r["id"] for r in funnel["shortlist"]]},
        selection={"c0000", *[r["id"] for r in funnel["finalists"]]}
        if funnel["finalists"]
        else set(),
        **{role: comparisons for role in SEEDS if role.startswith("trial_") or role == "effort4"},
    )
    expected = {(role, cid) for role, ids in stages.items() for cid in ids}
    workers = read(folder / "worker_calls.json")
    if (
        len(workers) != len(expected)
        or len({r["key"] for r in workers}) != len(workers)
        or len(workers) != design["total_dockings"] + len(comparisons)
        or expected != {(r["stage"], r["candidate"]) for r in workers}
    ):
        raise ValueError("Missing or repeated evaluation")
    for row in workers:
        role, cid = row["stage"], row["candidate"]
        parent = (
            folder if role == "effort4" else (run / "review" if role.startswith("trial_") else run)
        )
        t = task.model_copy(deep=True)
        if role == "effort4":
            t.docking.exhaustiveness = 4
        smiles = records[cid]["smiles"]
        data = engine.verify(parent / role / cid, row, smiles, t, SEEDS[role])
        if data["status"] == "ok":
            verified_pose(
                parent / role,
                cid,
                t.model_dump(mode="json"),
                SEEDS[role],
                dict(smiles=smiles, score=data["score"]),
            )
        elif role != "candidates" or records[cid]["status"] != "failed":
            raise ValueError("Unconfirmed evaluation")
    high = read(folder / "effort4/review.json")
    out = high["results"]
    if (
        high["status"] != "completed"
        or set(out) != comparisons
        or high["selected_candidate_id"] != selected
        or high["summary_sha256"] != sha256(run / "summary.json")
        or high["exhaustiveness"] != 4
        or high["seed"] != 2027
        or high["assay"] != candidate_assay(task, out["c0000"], out[selected])
    ):
        raise ValueError("Inconsistent high-effort review")
    for cid, v in out.items():
        if (
            v["score"] != read(folder / "effort4" / cid / "docking.json")["score"]
            or v["smiles"] != records[cid]["smiles"]
        ):
            raise ValueError("Inconsistent high-effort identity or score")
    chain = [selected]
    while chain[0] != "c0000":
        parent = records[chain[0]]["parent_id"]
        if parent in chain:
            raise ValueError("Cyclic candidate ancestry")
        chain.insert(0, parent)
    trials = [round(t["baseline"] - t["selected"], 6) for t in report["review"]["trials"]]
    final = {r["id"]: r["score"] for r in funnel["finalists"]}
    delta2 = round(funnel["selection_baseline"] - final[selected], 6) if selected in final else None
    row = dict(
        arm=arm,
        policy=actual_policy,
        selected=selected,
        selected_smiles=records[selected]["smiles"],
        chain=chain,
        proposals=funnel["proposed"],
        eligible=funnel["eligible"],
        invalid=funnel["invalid"],
        duplicates=funnel["duplicates"],
        constraints=funnel["constraints"],
        calls=index["tool_calls"],
        tool_sha256=sha256(run / "tool_calls.jsonl"),
        search_cost=report["dockings"],
        selection_cost=funnel["selection_dockings"],
        review_cost=design["review_dockings"],
        high_cost=len(out),
        worker_calls=len(workers),
        cache_hits=sum(r["cache_hit"] for r in workers),
        search_delta=round(summary["improvement_kcal_mol"], 6),
        selection_delta=delta2,
        trials=trials,
        worst=min(trials),
        passed=index["all_score_checks_passed"],
        high_delta=round(high["assay"]["improvement_kcal_mol"], 6),
        high_pass=high["assay"]["passes_computational_assay"],
        search_rmsd=report["review"]["search_rmsd"],
        review_rmsd=[t["rmsd"] for t in report["review"]["trials"]],
        high_rmsd=out["c0000"]["reference_pose_rmsd_angstrom"],
        design_sha256=sha256(folder / "design.json"),
    )
    row["all_pass"] = (
        row["passed"]
        and row["high_pass"]
        and delta2 is not None
        and delta2 >= protocol["threshold"]
    )
    return row


def arm_run(args):
    root, base, assays, references, arm, policy_path, protocol, audit = args
    folder = root / arm
    task, _ = prepared("1IEP", base)
    engine = PairedDocking(root / "cache", task, create=not audit)
    if engine.assets != protocol["assets"] or source_sha256() != protocol["engine"]:
        raise ValueError("Engine changed after lock")
    if folder.exists() and not (folder / "seal.json").exists() and not audit:
        if (root / "results.json").exists() or folder.is_symlink():
            raise ValueError("Refuse to replace a published or linked arm")
        (root / "interrupted").mkdir(exist_ok=True)
        os.rename(folder, root / "interrupted" / (arm + "-" + uuid.uuid4().hex))
    if not folder.exists() and not audit:
        run_design(
            "1IEP",
            folder,
            root=base,
            seed=2026,
            search_dockings=17,
            strategy="iterative",
            edit_policy=policy_path,
            references=references,
            assays=assays,
            dock_fn=engine,
        )
        verify_submission(folder / "run", 2027, 4, output=folder / "effort4", dock_fn=engine)
        freeze(folder / "worker_calls.json", engine.receipts)
    row = check_arm(root, folder, arm, protocol, engine)
    freeze(folder / "seal.json", dict(row=row, files=fingerprints(folder)), audit=audit)
    print(
        arm,
        row["selected"],
        row["search_delta"],
        row["selection_delta"],
        row["trials"],
        row["high_delta"],
        flush=True,
    )
    return row


def export(root, rows, audit):
    csv_data, poses = io.StringIO(newline=""), io.StringIO()
    writer = csv.DictWriter(csv_data, fieldnames=list(rows[0]))
    writer.writeheader()
    with Chem.SDWriter(poses) as stream:
        for row in rows:
            fields = {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
            writer.writerow(fields)
            path = root / row["arm"] / "run/candidates" / row["selected"] / "best.sdf"
            mol = next(iter(Chem.SDMolSupplier(str(path))))
            mol.SetProp("_Name", "ABL1-" + row["arm"] + "-" + row["selected"])
            for k, v in fields.items():
                if v is not None:
                    mol.SetProp(k, str(v))
            stream.write(mol)
    for file, body in [("wide.csv", csv_data), ("wide.sdf", poses)]:
        target = root / file
        contents = body.getvalue().encode("utf-8")
        if audit or target.exists():
            if target.read_bytes() != contents:
                raise ValueError("Changed export")
        else:
            staged = target.with_suffix(".partial")
            staged.write_bytes(contents)
            os.replace(staged, target)
    freeze(root / "results.json", rows, audit=audit)


def run(root, study, control, base, assays, workers, audit):
    study_plan = read(study / "protocol.json")
    options = {
        "original": None,
        **{f"v{n}": study / f"policies/v{n}.json" for n in study_plan["arms"]},
        "fixed": control / "policy.json",
    }
    hashes = {}
    if read(control / "protocol.json")["main"] != sha256(study / "protocol.json"):
        raise ValueError("Mismatched comparator")
    for name, path in options.items():
        policy = load_policy(path) if path else None
        if policy and policy["split"] != study_plan["split_sha256"]:
            raise ValueError("Wrong training split")
        hashes[name] = policy["sha256"] if policy else None
    task, _ = prepared("1IEP", base)
    evidence = root / "evidence"
    if not audit:
        evidence.mkdir(exist_ok=True)
    ref = evidence / "tutorial_reference.json"
    if audit and not (root / "protocol.json").is_file():
        raise ValueError("Missing frozen protocol")
    if (root / "protocol.json").is_file():
        ref = Path(read(root / "protocol.json")["reference_path"])
        if not ref.is_file():
            raise ValueError("Missing bound reference")
    bind_design_evidence(
        task, base, evidence, prepared=True, assays=assays, references=ref if ref.exists() else None
    )
    ref = task.target.references
    if not ref or task.min_improvement != 0.5:
        raise ValueError("Expected prepared 1IEP with references and the original threshold")
    engine = PairedDocking(root / "cache", task, create=not audit)
    protocol = dict(
        study=sha256(study / "protocol.json"),
        control=sha256(control / "protocol.json"),
        driver=sha256(Path(__file__)),
        engine=source_sha256(),
        versions=versions(),
        arms=hashes,
        assets=engine.assets,
        assays=sha256(assays),
        reference_path=str(ref),
        references=sha256(ref),
        seeds=SEEDS,
        threshold=0.5,
        pool=plan(2026, 17, "iterative"),
        use="Report every arm. One ABL1 example, excluded from training, validation and policy promotion.",
    )
    freeze(root / "protocol.json", protocol, audit=audit)
    jobs = [
        (root, base, assays, ref, name, path, protocol, audit) for name, path in options.items()
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(arm_run, jobs))
    export(root, rows, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "study", "control", "data-root", "assays"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=3)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if not args.audit:
        root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("r" if args.audit else "a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            root,
            args.study.resolve(),
            args.control.resolve(),
            args.data_root.resolve(),
            args.assays.resolve(),
            args.workers,
            args.audit,
        )
