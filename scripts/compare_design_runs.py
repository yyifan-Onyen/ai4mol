"""Reproduce or audit the internal development comparison of local design strategies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from ligand_opt.design import run_design
from ligand_opt.design_audit import trajectory_index
from ligand_opt.utils import sha256, write_json

CASES = {
    "initial": ["1IEP", "blind", "P00533", "CDK2", "ESR1", "PARP1"],
    "additional": ["P49137", "P53779", "P19793", "P29476"],
}
ARMS = {"guided": 13, "funnel": 9, "wide": 17}
RAW = Path(__file__).resolve().parents[1] / "data/demo/1iep_receptorH.pdb"


def location(root, group, arm, target):
    if group == "initial":
        return root / ("control" if arm == "guided" else arm) / target
    return root / "other" / arm / target


def run_all(root):
    root.mkdir(parents=True, exist_ok=False)
    for group, targets in CASES.items():
        for target in targets:
            value = RAW.read_bytes() if target == "blind" else target
            for arm, limit in ARMS.items():
                run_design(
                    value,
                    location(root, group, arm, target),
                    seed=2026,
                    strategy="guided" if arm == "guided" else "funnel",
                    search_dockings=limit,
                )


def row(folder, arm):
    index = trajectory_index(folder)
    protocol = json.loads((folder / "run/protocol.json").read_text())
    task = protocol["task"]
    data = json.loads((folder / "design.json").read_text())
    r = json.loads((folder / "report.json").read_text())
    source = json.loads((folder / "source.json").read_text())
    f = r.get("funnel", {})
    actual = (
        len(source["screen"])
        + r["dockings"]
        + f.get("selection_dockings", 0)
        + (3 if index["retained_baseline"] else 6)
    )
    if (
        index["policy"] != ("funnel" if arm == "wide" else arm)
        or task["budget"]["max_docking_evaluations"] != ARMS["wide" if arm == "iterative" else arm]
        or r["seed"] != 2026
        or r["scoring"] != "vina"
        or task["docking"]["exhaustiveness"] != 2
        or r["threshold"] != 0.5
        or r != data["report"]
        or actual != data["total_dockings"]
    ):
        raise ValueError(f"Unexpected comparison conditions at {folder}")
    marker = [
        index["receptor_sha256"],
        task["target"]["pocket"],
        task["initial_ligand"]["smiles"],
        task["constraints"],
        task["docking"],
        source["screen"],
        r["search"]["baseline"],
    ]

    def gain(pair):
        if index["retained_baseline"]:
            return None
        return round(pair["baseline"] - pair["selected"], 6)

    repeats = [gain(t) for t in r["review"]["trials"]]
    ids = [v["id"] for v in f.get("shortlist", [])]
    outcome = dict(
        total=actual,
        proposed=data["proposals"],
        eligible=f.get("eligible"),
        shortlist=ids,
        finalists=len(f["finalists"]) if f else None,
        selected=r["selected"],
        search_gain=gain(r["search"]),
        repeat_gains=repeats,
        repeat_median=None if index["retained_baseline"] else median(repeats),
        passed=index["all_score_checks_passed"],
        summary_sha256=sha256(folder / "run/summary.json"),
    )
    return marker, outcome


def compare(root, output):
    rows = []
    for group, targets in CASES.items():
        for target in targets:
            arms = {}
            reference = None
            for arm in ARMS:
                folder = location(root, group, arm, target)
                marker, arms[arm] = row(folder, arm)
                if reference is not None and marker != reference:
                    raise ValueError(f"Starting conditions changed for {target}")
                reference = marker
            if arms["funnel"]["shortlist"] != arms["wide"]["shortlist"][:8]:
                raise ValueError(f"Shortlists are not nested for {target}")
            rows.append(dict(group=group, target=target, arms=arms))
    groups = {}
    for group in [*CASES, "all"]:
        totals = {}
        for arm in ARMS:
            entries = [r["arms"][arm] for r in rows if group == "all" or r["group"] == group]
            totals[arm] = dict(
                inputs=len(entries),
                passed=sum(e["passed"] for e in entries),
                new_submissions=sum(e["selected"] != "c0000" for e in entries),
                total_dockings=sum(e["total"] for e in entries),
            )
        groups[group] = totals
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pairs.json", rows)
    write_json(output / "totals.json", groups)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Run all 30 designs into a NEW root before auditing"
    )
    args = parser.parse_args()
    if args.execute:
        run_all(args.root)
    print(json.dumps(compare(args.root, args.output), indent=2))
