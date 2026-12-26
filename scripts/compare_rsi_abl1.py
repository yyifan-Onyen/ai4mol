"""Out-of-sample demonstration on the historical ABL1 task with an additional locked check."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from run_rsi_study import freeze

from ligand_opt.edit_policy import digest, load_policy
from ligand_opt.models import Task
from ligand_opt.molecular_audit import audit_search, verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.report import build_report
from ligand_opt.rsi_search import run_local
from ligand_opt.rsi_study import metrics, read
from ligand_opt.utils import sha256, source_sha256, write_json
from ligand_opt.workflow_replay import verify_submission


def verify_assets(engine, folder, protocol):
    """Check compatibility before a long run or cache import, without writing a cache."""
    if (
        engine.assets["receptor"] != protocol["receptor_sha256"]
        or engine.assets["reference"] != protocol["reference_sha256"]
        or any(protocol["versions"][k] != v for k, v in engine.assets["tools"].items())
        or any(
            sha256(folder / "source_snapshot" / (k + ".py")) != v
            for k, v in engine.assets["code"].items()
        )
    ):
        raise ValueError("Archived docking assets differ from the current workflow")


def admit_existing(engine, folder, protocol):
    """Import a previous local trial only after verifying the same preparation and engines."""
    verify_assets(engine, folder, protocol)
    for path in sorted([*folder.glob("candidates/c*"), *folder.glob("review/trial_*/c*")]):
        request = read(path / "request.json")
        data = read(path / "docking.json")
        if data["status"] != "ok":
            continue
        if request["task"] != protocol["task"] or data["pose_sdf"] != str(path / "best.sdf"):
            raise ValueError("Incomplete or mismatched source")
        key = digest([engine.assets, request])
        dest = engine.root / key
        if dest.exists():
            continue
        with tempfile.TemporaryDirectory(dir=engine.root) as tmp:
            part = Path(tmp) / "worker"
            shutil.copytree(path, part)
            write_json(part / "docking.json", dict(data, pose_sdf=str(dest / "best.sdf")))
            write_json(
                part / "receipt.json",
                dict(
                    key=key,
                    assets=engine.assets,
                    hashes={p.name: sha256(p) for p in part.iterdir() if p.is_file()},
                ),
            )
            os.rename(part, dest)


def preserve_incomplete(root, folder, receipt, result, *, audit):
    """A partial run is never an input. Keep it for inspection and reuse sealed workers."""
    if audit or not folder.exists() or receipt.is_file():
        return
    if (root / "abl1/results.json").exists() or result.exists() or folder.is_symlink():
        raise ValueError("Missing worker receipts for a committed or linked run")
    dest = (
        root
        / "abl1/interrupted"
        / (folder.parent.name + "-" + folder.name + "-" + uuid.uuid4().hex)
    )
    dest.parent.mkdir(exist_ok=True)
    os.rename(folder, dest)


def example(root, folder, policy, task, protocol, *, audit):
    checks = root / "abl1" / folder.name
    cache = root / "abl1" / "cache"
    dock = PairedDocking(cache, task, create=not audit)
    preserve_incomplete(
        root, folder, folder / "worker_calls.json", checks / "result.json", audit=audit
    )
    if not folder.exists() and not audit:
        result = run_local(task, folder, 2026, policy=policy, review=True, dock_fn=dock)
        if result["status"] != "completed":
            raise ValueError("Incomplete local workflow")
        write_json(folder / "worker_calls.json", dock.receipts)
    current = read(folder / "protocol.json")
    if (
        current["task"] != protocol["task"]
        or current["source_sha256"] != source_sha256()
        or current["seed"] != 2026
        or current["review_plan"] != protocol["review_plan"]
        or current["assay_evidence_sha256"] != protocol["assay_evidence_sha256"]
        or current["target_references_sha256"] != protocol["target_references_sha256"]
        or read(folder / "edit_policy.json") != policy
    ):
        raise ValueError("Unbound example inputs")
    audit_search(folder, task.target.assays)
    report = build_report(folder, task.target.assays)
    row = metrics(folder)
    if row["tool_errors"] or row["api_requests"] or row["cached_evaluations"]:
        raise ValueError("Unexpected tool errors or model request")
    high = checks / "effort4"
    high_task = task.model_copy(deep=True)
    high_task.docking.exhaustiveness = 4
    extra = PairedDocking(cache, high_task, create=not audit)
    preserve_incomplete(
        root, high, checks / "worker_calls.json", checks / "result.json", audit=audit
    )
    if not high.exists() and not audit:
        high.parent.mkdir(exist_ok=True, parents=True)
        verify_submission(folder, 2027, 4, output=high, dock_fn=extra)
        write_json(checks / "worker_calls.json", extra.receipts)
    proof = read(high / "review.json")
    ids = {"c0000", row["selected"]}
    if (
        proof["status"] != "completed"
        or proof["summary_sha256"] != sha256(folder / "summary.json")
        or proof["seed"] != 2027
        or proof["exhaustiveness"] != 4
        or proof["selected_candidate_id"] != row["selected"]
        or set(proof["results"]) != ids
    ):
        raise ValueError("Changed post-selection comparison")
    for cid, r in proof["results"].items():
        if r["smiles"] != read(folder / "candidates" / cid / "request.json")["smiles"]:
            raise ValueError("Post-selection identity changed")
        verified_pose(high, cid, high_task.model_dump(mode="json"), 2027, r)
    delta = round(
        proof["results"]["c0000"]["score"] - proof["results"][row["selected"]]["score"], 6
    )
    if abs(delta - proof["assay"]["improvement_kcal_mol"]) > 1e-8:
        raise ValueError("Inconsistent high-effort difference")
    calls = read(folder / "worker_calls.json")
    extra_calls = read(checks / "worker_calls.json")
    if (
        len(calls) != row["search_cost"] + row["review_cost"]
        or len(extra_calls) != len(ids)
        or len({c["key"] for c in calls + extra_calls}) != len(calls + extra_calls)
    ):
        raise ValueError("Missed or repeated worker")
    for log in calls:
        role, cid = log["stage"], log["candidate"]
        seed = {"candidates": 2026, "trial_1": 2027, "trial_2": 2028, "trial_3": 2029}[role]
        worker = folder / ("review" if seed != 2026 else "") / role / cid
        dock.verify(worker, log, read(worker / "request.json")["smiles"], task, seed)
    for log in extra_calls:
        worker = high / log["candidate"]
        extra.verify(worker, log, read(worker / "request.json")["smiles"], high_task, 2027)
    row.update(
        name=folder.name,
        policy=policy["sha256"],
        search_rmsd=report["review"]["search_rmsd"],
        review_rmsd=[r["rmsd"] for r in report["review"]["trials"]],
        high_rmsd=proof["results"]["c0000"]["reference_pose_rmsd_angstrom"],
        high_delta=delta,
        high_pass=proof["assay"]["passes_computational_assay"],
        high_cost=len(extra_calls),
        high_sha256=sha256(high / "review.json"),
        identical_requests=sum(c["cache_hit"] for c in calls + extra_calls),
    )
    freeze(checks / "result.json", row, audit=audit)
    print(row["name"], row["selected"], row["search_delta"], row["trials"], delta, flush=True)
    return row


def checked_example(source):
    protocol = read(source / "protocol.json")
    task = Task.model_validate(protocol["task"])
    if (
        protocol["method"] != "rsi"
        or task.target.pdb_id != "1IEP"
        or task.docking.exhaustiveness != 2
        or task.docking.conformer_fallback is not None
        or task.min_improvement != 0.5
        or protocol["seed"] != 2026
        or (protocol.get("review_plan") or {}).get("seeds") != [2027, 2028, 2029]
        or not task.target.assays
        or task.codex.evidence_mode != "required"
        or read(source / "summary.json")["status"] != "completed"
        or read(source / "review/review.json")["status"] != "completed"
    ):
        raise ValueError("Expected the bound ABL1 example and its original evidence")
    verify_assets(PairedDocking(source, task, create=False), source, protocol)
    audit_search(source, task.target.assays)
    build_report(source)
    return protocol, task


def compare(root, study, control, source, audit):
    plan = read(study / "protocol.json")
    if plan["engine_sha256"] != source_sha256() or read(control / "protocol.json")[
        "main"
    ] != sha256(study / "protocol.json"):
        raise ValueError("Incompatible study or control")
    protocol, task = checked_example(source)
    engine = PairedDocking(root / "abl1/cache", task, create=not audit)
    if not audit:
        admit_existing(engine, source, protocol)
    options = {f"v{n}": study / f"policies/v{n}.json" for n in plan["arms"]}
    options["fixed"] = control / "policy.json"
    freeze(
        root / "abl1/protocol.json",
        dict(
            study=sha256(study / "protocol.json"),
            control=sha256(control / "protocol.json"),
            engine=source_sha256(),
            driver=sha256(Path(__file__)),
            arms=list(options),
            inputs=sha256(source / "protocol.json"),
            search=2026,
            paired=[2027, 2028, 2029],
            high=dict(seed=2027, exhaustiveness=4),
            use="Report every version on ABL1 independently of validation. Never select or train here.",
        ),
        audit=audit,
    )
    rows = []
    for name, path in options.items():
        if not path.is_file() and not audit:
            print("WAITING FOR POLICY", name)
            continue
        policy = load_policy(path)
        if policy["split"] != plan["split_sha256"]:
            raise ValueError("Incompatible policy")
        rows.append(
            example(
                root, root / "experiments" / f"abl1-{name}", policy, task, protocol, audit=audit
            )
        )
    if len(rows) == len(options):
        freeze(root / "abl1/results.json", rows, audit=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["output", "study", "control", "source"]:
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if not args.audit:
        (root / "abl1").mkdir(exist_ok=True, parents=True)
    with (root / "abl1/.lock").open("r" if args.audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(
            root, args.study.resolve(), args.control.resolve(), args.source.resolve(), args.audit
        )
