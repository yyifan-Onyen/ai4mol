"""Index completed local designs without turning search scores into training labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .replicates import PAIRED
from .report import build_report
from .utils import sha256


def trajectory_index(folder: Path) -> dict:
    run = folder / "run"
    report = build_report(run)
    review = report["review"] or {}
    if review.get("rule") != PAIRED or report != json.loads((folder / "report.json").read_text()):
        raise ValueError("Expected a matching three-seed design report")
    protocol = json.loads((run / "protocol.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    source = json.loads((folder / "source.json").read_text())
    decisions = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    if (
        not decisions
        or decisions[0]["stage"] != "freeze_review"
        or decisions[0]["source_sha256"] != sha256(folder / "source.json")
        or any(decisions[0].get(k) != v for k, v in protocol["review_plan"].items())
        or source["task_sha256"] != sha256(folder / "task.yaml")
        or source["receptor_sha256"] != protocol["receptor_sha256"]
        or source["pocket"] != protocol["task"]["target"]["pocket"]
        or source["seed"] != report["seed"]
        or decisions[-1]["stage"] != "final_selection"
        or decisions[-1]["candidate_id"] != report["selected"]
        or summary["tool_caller"] != "local_policy"
        or report["method"] not in {"guided", "funnel", "iterative"}
    ):
        raise ValueError("Source, decisions or policy do not match this design")
    events = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
    latest = {event["candidate_id"]: event for event in events}
    with (run / "candidates.csv").open(newline="") as stream:
        ledger = {r["candidate_id"]: r for r in csv.DictReader(stream)}
    if latest.keys() != ledger.keys() or any(
        ("" if latest[cid].get(k) is None else str(latest[cid][k])) != row[k]
        for cid, row in ledger.items()
        for k in ("status", "step", "smiles", "score")
    ):
        raise ValueError("Trajectory does not match the candidate ledger")
    paths = [
        "task.yaml",
        "source.json",
        "report.json",
        "run/protocol.json",
        "run/summary.json",
        "run/candidates.csv",
        "run/review/review.json",
        "run/trajectory.jsonl",
        "run/decisions.jsonl",
        "run/tool_calls.jsonl",
    ]
    trials = review["trials"]
    if "funnel" in report:
        paths.append("run/funnel.json")
        if "edit_policy_sha256" in report["funnel"]:
            paths.append("run/edit_policy.json")
    result = {
        "format": "ligopt-trajectory-index-1",
        "task_id": summary["task_id"],
        "policy": report["method"],
        "actor": summary["tool_caller"],
        "site": source["site"],
        "receptor_sha256": protocol["receptor_sha256"],
        "candidate_events": len(events),
        "candidate_count": len(ledger),
        "tool_calls": len(report["calls"]),
        "decisions": len(decisions),
        "selected": report["selected"],
        "retained_baseline": report["selected"] == report["baseline"],
        "rule": PAIRED,
        "search_passed": report["search"]["passed"],
        "repeats_passed": sum(t["passed"] for t in trials),
        "repeats_total": len(trials),
        "all_score_checks_passed": report["search"]["passed"] and all(t["passed"] for t in trials),
        "experimentally_validated": False,
        "training_label": None,
        **({"funnel": report["funnel"]} if "funnel" in report else {}),
        "sha256": {path: sha256(folder / path) for path in paths},
    }
    saved = folder / "trajectory_index.json"
    if saved.exists() and json.loads(saved.read_text()) != result:
        raise ValueError("Archived trajectory index no longer matches the run")
    return result


def export_index(folders: list[Path], output: Path) -> None:
    records = [trajectory_index(folder) for folder in folders]
    if len({r["sha256"]["run/protocol.json"] for r in records}) != len(records):
        raise ValueError("Duplicate design archive")
    with output.open("x") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_index(args.folders, args.output)
