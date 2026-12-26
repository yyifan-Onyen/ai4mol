"""Paired development audit of one pool and three rounds under the same cost ceilings."""

import argparse
import json
from pathlib import Path

from compare_design_runs import CASES, RAW, location, row

from ligand_opt.design import run_design
from ligand_opt.utils import write_json


def trace(folder, method):
    marker, outcome = row(folder, method)
    report = json.loads((folder / "report.json").read_text())
    f = report["funnel"]
    if f["proposal_cap"] != 64 or f["shortlist_cap"] != 16 or f["finalist_cap"] != 3:
        raise ValueError("Mismatched caps")
    winner = outcome["selected"]
    rounds = f.get("rounds", [])
    retained = winner == "c0000"
    if method == "iterative":
        if f["edit_caps"] != [32, 20, 12] or f["dock_caps"] != [8, 5, 3]:
            raise ValueError("Unexpected schedule")
        picks = {x["id"]: (x, r["number"]) for r in rounds for x in r["picked"]}
        depth = 0
        cursor = winner
        while cursor != "c0000":
            cursor = picks[cursor][0]["parent"]
            depth += 1
        generated, docked = (
            (None, None) if retained else (picks[winner][0]["origin"], picks[winner][1])
        )
        backfilled = sum(x["origin"] < n for x, n in picks.values())
    else:
        depth = int(not retained)
        generated = docked = depth or None
        backfilled = 0
    outcome.update(
        depth=depth,
        generated=generated,
        docked=docked,
        backfilled=backfilled,
        selection_gain=None
        if retained
        else round(
            f["selection_baseline"] - next(x["score"] for x in f["finalists"] if x["id"] == winner),
            6,
        ),
    )
    return marker, outcome


def compare(previous, multi, output):
    pairs = []
    for group, targets in CASES.items():
        for target in targets:
            start, wide = trace(location(previous, group, "wide", target), "wide")
            reference, iterative = trace(multi / target, "iterative")
            if start != reference:
                raise ValueError(f"Mismatched inputs for {target}")
            pairs.append(dict(group=group, target=target, wide=wide, iterative=iterative))

    totals = {}
    for method in ("wide", "iterative"):
        rows = [pair[method] for pair in pairs]
        totals[method] = dict(
            inputs=len(rows),
            submitted=sum(bool(r["depth"]) for r in rows),
            passed=sum(r["passed"] for r in rows),
            total_dockings=sum(r["total"] for r in rows),
            attempts=sum(len(r["shortlist"]) for r in rows),
            backfilled=sum(r["backfilled"] for r in rows),
            deeper_submitted=sum(r["depth"] > 1 for r in rows),
            deeper_passed=sum(r["depth"] > 1 and r["passed"] for r in rows),
        )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pairs.json", pairs)
    write_json(output / "totals.json", totals)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Root created by compare_design_runs.py")
    parser.add_argument("multi", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Run ten new iterative designs first"
    )
    args = parser.parse_args()
    if args.execute:
        args.multi.mkdir(parents=True, exist_ok=False)
        for targets in CASES.values():
            for name in targets:
                value = RAW.read_bytes() if name == "blind" else name
                run_design(value, args.multi / name, seed=2026, strategy="iterative")
    print(compare(args.previous, args.multi, args.output))
