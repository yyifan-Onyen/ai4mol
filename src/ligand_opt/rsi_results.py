"""Paired summaries. Targets, not individual analogues, are the resampling units."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .rsi_study import aggregate, promote

RESAMPLES = 20_000
RESAMPLE_SEED = 30701


def paired(rows, reference):
    def indexed(items):
        mapping = {(r["dataset"], r["target"], r["task_id"]): r for r in items}
        if not items or len(mapping) != len(items):
            raise ValueError("Repeated or empty comparison group")
        return mapping

    new, old = indexed(rows), indexed(reference)
    if new.keys() != old.keys():
        raise ValueError("The compared arms must use the same tasks")
    groups = defaultdict(list)
    wins = losses = both = changed = 0
    for key in sorted(new):
        a, b = new[key], old[key]
        wins += int(a["passed"] and not b["passed"])
        losses += int(b["passed"] and not a["passed"])
        both += int(a["passed"] and b["passed"])
        changed += int(a.get("selected_smiles") != b.get("selected_smiles"))
        groups[key[1]].append(int(a["passed"]) - int(b["passed"]))
    deltas = np.array([np.mean(group) for group in groups.values()])
    rng = np.random.default_rng(RESAMPLE_SEED)
    samples = rng.choice(deltas, (RESAMPLES, len(deltas)), replace=True).mean(axis=1)
    bounds = np.quantile(samples, [0.025, 0.975]).tolist() if len(deltas) > 1 else [None, None]
    return dict(
        tasks=len(new),
        targets=len(groups),
        wins=wins,
        losses=losses,
        both=both,
        neither=len(new) - wins - losses - both,
        changed=changed,
        difference=round(float(deltas.mean()), 8),
        lower=bounds[0],
        upper=bounds[1],
    )


def population(rows, arms):
    groups = {arm: [r for r in rows if r["arm"] == arm] for arm in arms}
    if sum(map(len, groups.values())) != len(rows):
        raise ValueError("Unknown arm in comparison")
    result = {}
    for arm, group in groups.items():
        targets = sorted({r["target"] for r in group})
        per_target = {}
        for name in targets:
            s = aggregate([r for r in group if r["target"] == name])
            per_target[name] = {
                k: s[k] for k in ["tasks", "passed", "macro_worst", "search_pass", "failed"]
            }
        result[arm] = dict(
            **aggregate(group),
            vs_cold=paired(group, groups["v0"]),
            vs_fixed=paired(group, groups["fixed"]),
            by_target=per_target,
        )
    return result


def selection_history(summary, selection, arms):
    current = 0
    rows = []
    history = []
    for version in arms[1:]:
        a, b = summary[f"v{current}"], summary[f"v{version}"]
        accept = promote(a, b)
        rows.append(
            dict(
                incumbent=current,
                challenger=version,
                advance=accept,
                more=b["passed"] > a["passed"],
                macro=b["macro_pass"] > a["macro_pass"],
                stable=b["macro_worst"] is not None
                and a["macro_worst"] is not None
                and b["macro_worst"] >= a["macro_worst"],
                reliable=b["failed"] <= a["failed"]
                and not (b["cached_evaluations"] or b["tool_errors"] or b["api_requests"]),
            )
        )
        history.append(dict(incumbent=current, challenger=version, advance=accept))
        if accept:
            current = version
    if history != selection["history"] or current != selection["selected"]:
        raise ValueError("Validation decision changed")
    return rows
