"""Match a four-wave experiment and its independent panel across two fixed search efforts.

This command only reads sealed local reports. It never runs training, docking or OpenAI.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from verify_rsi_export import (
    ARMS,
    comparison_tables,
    csv_bytes,
    ensure_disjoint,
    normalized_task,
    read_report,
    require,
    sha,
)

from ligand_opt.rsi_results import paired

__all__ = ["ARMS", "audit", "ensure_disjoint", "matched_outputs", "normalized_task", "read_report"]


def matched_outputs(sets):
    """Include NumPy's target resampling in the full analysis."""
    return comparison_tables(sets, paired)


def audit(folders, output, read_only):
    sets = {k: read_report(path, k[0], panel=k[1]) for k, path in folders.items()}
    for e in (2, 4):
        ensure_disjoint(sets[e, False], sets[e, True])
    tab, targets, contrasts = matched_outputs(sets)
    result = {}
    for (e, p), case in sets.items():
        key = ("holdout" if p else "stream") + str(e)
        result[key] = {k: case[k] for k in ("manifest", "split", "engine", "counts", "lock")}
    assets = {"matched.csv": csv_bytes(tab), "targets.csv": csv_bytes(targets)}
    original = sets[4, False]["protocol"]
    obj = dict(
        format="ligopt-effort-comparison-1",
        scope="Matched sensitivity analysis. Same inputs, separate feedback at each effort. Do not pool outcomes or update a published policy.",
        original_description_mismatch="effort-2" in original["objective"],
        sources=result,
        contrasts=contrasts,
        artifacts={k: sha(v) for k, v in assets.items()},
    )
    assets["results.json"] = (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()
    if read_only:
        require(
            all((output / n).read_bytes() == b for n, b in assets.items()), "changed paired release"
        )
    else:
        require(not output.exists() and not output.is_symlink(), "choose a new export directory")
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            dest = Path(temp) / "matched"
            dest.mkdir()
            for name, data in assets.items():
                (dest / name).write_bytes(data)
            dest.rename(output)
    print("VERIFIED", len(tab), "policy comparisons over", len(targets) // 2, "target groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stream2", "holdout2", "stream4", "holdout4", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    reports = {
        (e, p): getattr(args, ("holdout" if p else "stream") + str(e)).resolve()
        for e in [2, 4]
        for p in [False, True]
    }
    audit(reports, args.output.resolve(), args.audit)
