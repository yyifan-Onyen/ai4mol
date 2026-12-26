"""Optional offline audit of discarded proposals. Never used for selection or validation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ligand_opt.docking import dock
from ligand_opt.reassessment import finished_run
from ligand_opt.report import build_report
from ligand_opt.utils import sha256, utc_now, write_json


def audit(folder: Path, output: Path, workers=2):
    run = folder.resolve() / "run"
    task, protocol, _ = finished_run(run)
    report = build_report(run)
    funnel = report["funnel"]
    trace = run / "trajectory.jsonl"
    candidates = {r["candidate_id"]: r for r in map(json.loads, trace.read_text().splitlines())}
    held = [cid for cid, r in candidates.items() if r["status"] == "not_shortlisted"]
    if len(held) != funnel["eligible"] - len(funnel["shortlist"]):
        raise ValueError("Expected all excluded candidates")
    digest = sha256(run / "summary.json")
    output = output.resolve()
    if output.is_relative_to(folder.resolve()):
        raise ValueError("Write the diagnostic outside the original design")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "protocol.json",
        dict(
            started=utc_now(),
            summary_sha256=digest,
            trace_sha256=sha256(trace),
            rule="Redock all viable exclusions once on original search seed only.",
            excluded=held,
            seed=protocol["seed"],
        ),
    )

    def measure(cid):
        result = dock(candidates[cid]["smiles"], task, output / cid, protocol["seed"])
        return dict(id=cid, score=result["score"] if result["status"] == "ok" else None)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        excluded = list(pool.map(measure, held))
    if sha256(run / "summary.json") != digest:
        raise ValueError("Source changed during audit")

    def best(rows):
        return min((r["score"] for r in rows if r["score"] is not None), default=None)

    short = best(funnel["shortlist"])
    all_best = best([*funnel["shortlist"], *excluded])
    summary = dict(
        eligible=funnel["eligible"],
        additional_dockings=len(held),
        failed=sum(r["score"] is None for r in [*funnel["shortlist"], *excluded]),
        baseline=report["search"]["baseline"],
        best_shortlisted=short,
        best_all=all_best,
        missed_at_cutoff=sum(
            r["score"] is not None
            and report["search"]["baseline"] - r["score"] >= report["threshold"]
            for r in excluded
        ),
        best_score_gap=short - all_best if short is not None else None,
    )
    write_json(output / "excluded.json", excluded)
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.output, args.workers), indent=2))
