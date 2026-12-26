"""Cross both seeds and effort settings on the already locked submission, without reselection."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ligand_opt.docking import dock
from ligand_opt.reassessment import finished_run
from ligand_opt.report import build_report
from ligand_opt.utils import sha256, utc_now, write_json


def audit(run: Path, output: Path):
    run, output = run.resolve(), output.resolve()
    task, protocol, molecules = finished_run(run)
    report = build_report(run)
    if len(molecules) != 2 or not report["review"]:
        raise ValueError("Use an archive with a different submitted ligand and a repeat")
    review = json.loads((run / "review/review.json").read_text())
    if (
        task.initial_ligand.reference_sdf
        and sha256(task.initial_ligand.reference_sdf) != protocol["reference_sha256"]
    ):
        raise ValueError("Changed reference pose")
    seeds = [report["seed"], review["seed"]]
    efforts = [task.docking.exhaustiveness, review["exhaustiveness"]]
    if len(set(efforts)) != 2:
        raise ValueError("This diagnostic is for historical runs that changed effort at review")
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(
        start=utc_now(),
        ids=list(molecules),
        seeds=seeds,
        efforts=efforts,
        protocol_sha256=sha256(run / "protocol.json"),
        summary_sha256=sha256(run / "summary.json"),
        threshold=report["threshold"],
        engine=report["scoring"],
    )
    write_json(output / "plan.json", plan)

    def compare(cell):
        seed, effort = cell
        local = task.model_copy(deep=True)
        local.docking.exhaustiveness = effort
        folder = output / f"seed_{seed}_effort_{effort}"
        a, b = [dock(smiles, local, folder / cid, seed) for cid, smiles in molecules.items()]
        row = dict(seed=seed, exhaustiveness=effort, status="failed")
        if a["status"] == b["status"] == "ok":
            gain = a["score"] - b["score"]
            row.update(
                status="completed",
                baseline=a["score"],
                selected=b["score"],
                gain=gain,
                passed=gain >= task.min_improvement,
                reference_rmsd=a.get("reference_pose_rmsd_angstrom"),
            )
        return row

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(compare, [(s, e) for s in seeds for e in efforts]))
    result = dict(
        plan=plan,
        rows=rows,
        status="completed" if all(r["status"] == "completed" for r in rows) else "failed",
    )
    write_json(output / "crossed.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run, args.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(result["status"] != "completed")
