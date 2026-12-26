"""Re-estimate search feedback at independent seeds on experience tasks only."""

from __future__ import annotations

import math
from statistics import median

from .edit_policy import features, outcome, sites

CALIBRATION_SEEDS = (9127, 16543)
CREDIT = ("median", "minimum")


def paired_credit(row, parent, extra):
    """Never mix different seeds, failed measurements, or scores for another parent."""
    base = outcome(row, parent)
    if base is None or row["status"] != "ok":
        return {method: base for method in CREDIT}
    rewards = [base]
    for seed in CALIBRATION_SEEDS:
        records = extra[seed]
        a, b = records[parent["candidate_id"]], records[row["candidate_id"]]
        if a["status"] != "ok" or b["status"] != "ok":
            return {method: None for method in CREDIT}
        if any(
            type(r["score"]) not in (int, float) or not math.isfinite(r["score"])
            for r in [a, b, row, parent]
        ):
            raise ValueError("Invalid calibration energy")
        rewards.append(outcome(b, a))
    return {"median": median(rewards), "minimum": min(rewards)}


def calibrated_labels(rows, extra):
    labels = {method: [] for method in CREDIT}
    for row in rows.values():
        if row["is_initial"]:
            continue
        parent = rows[row["parent_id"]]
        edit = row["edit"]
        rewards = paired_credit(row, parent, extra)
        for method, value in rewards.items():
            if value is not None:
                keys = features(
                    sites(parent)[edit["atom_index"]], edit["operation"], edit["fragment_smiles"]
                )
                labels[method].append((keys, value))
    return labels
