"""Counterfactual ordering of a frozen terminal batch. Never skip an adaptive training label."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path

from audit_rsi_poses import cohort
from learn_rsi_lineages import ARMS, SCREEN, WAVES
from refine_rsi_abl1 import TIEBREAK, compare, deltas, nominate
from run_rsi_study import freeze

from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def order(observations, threshold):
    """Put the more selective check first, using only finished, paired prior outcomes."""
    if not observations or not math.isfinite(threshold):
        raise ValueError("Expected measured prior pairs")
    passed = {k: 0 for k in SCREEN}
    for pair in observations:
        if set(pair) != set(SCREEN) or any(
            v is None or not math.isfinite(v) for v in pair.values()
        ):
            raise ValueError("Training requires complete prior pairs")
        for k in SCREEN:
            passed[k] += int(pair[k] >= threshold)
    return dict(prior=len(observations), passed=passed, sequence=sorted(SCREEN, key=passed.get))


def route(sequence, ids, read_gain, threshold, *, terminal):
    """Preserve every future learning label. Only a measured failure can short circuit the last batch."""
    if len(sequence) != 2 or set(sequence) != set(SCREEN) or len(set(ids)) != len(ids):
        raise ValueError("Invalid checks or duplicated candidates")
    if type(terminal) is not bool or not math.isfinite(threshold):
        raise ValueError("Invalid terminal flag or threshold")
    decisions = {}
    for cid in ids:
        results = {}
        for stage in sequence:
            value = read_gain(cid, stage)
            if value is None or not math.isfinite(value):
                raise ValueError("Worker failure is not a negative label")
            results[stage] = value
            if terminal and value < threshold:
                break
        decisions[cid] = dict(
            observed=results,
            passed=len(results) == len(sequence) and min(results.values()) >= threshold,
        )
    return decisions


def replay(root, source, workers):
    task, items = cohort(root)
    _, prior = cohort(source)
    meta = read(root / "protocol.json")
    submission = read(root / "lock.json")
    if (
        meta["format"] != "abl1-lineage-1"
        or meta["waves"] != WAVES
        or meta["source"]
        != {
            k: sha256(source / k)
            for k in (
                "protocol.json",
                "results.json",
                "lock.json",
                "workers.json",
                "new_children.csv",
            )
        }
        or meta["assets"] != read(source / "protocol.json")["assets"]
    ):
        raise ValueError("Wrong historical observation source")
    population = {cid: row[0] for cid, row in items.items()}
    scores = compare(root, task, population, SCREEN, workers, True)
    threshold = task.min_improvement
    observed = [
        dict(zip(SCREEN, entry[1:], strict=True)) for cid, entry in prior.items() if cid != "c0000"
    ]
    which = {a: [] for a in ARMS}
    by_id = {}
    costs = []
    eligible = set()
    saved = []
    for wave in range(1, WAVES + 1):
        plan = read(root / f"wave{wave}-plan.json")
        batch = read(root / f"wave{wave}-results.json")
        new = {k: v for k, v in plan["new"].items() if k != "c0000"}
        if (
            not new
            or set(new) & by_id.keys()
            or any(population[k] != v for k, v in new.items())
            or batch["plan"] != sha256(root / f"wave{wave}-plan.json")
        ):
            raise ValueError("Changed physical batch")
        policy = order(observed, threshold)
        terminal = wave == WAVES
        chosen = route(
            policy["sequence"],
            list(new),
            lambda c, k: deltas(scores, c, [k])[0],
            threshold,
            terminal=terminal,
        )
        primary = route(
            list(SCREEN),
            list(new),
            lambda c, k: deltas(scores, c, [k])[0],
            threshold,
            terminal=terminal,
        )
        for cid, d in chosen.items():
            gains = deltas(scores, cid, SCREEN)
            if (
                tuple(gains) != items[cid][1:]
                or d["passed"] != (min(gains) >= threshold)
                or d["passed"] != primary[cid]["passed"]
            ):
                raise ValueError("Modified pass condition")
            if d["passed"]:
                eligible.add(cid)
            if len(d["observed"]) == 1:
                saved.append(cid)
            if not terminal:
                observed.append(d["observed"])
            by_id[cid] = dict(wave=wave, **d)
        for a in ARMS:
            for obs in batch["observations"][a]:
                cid = obs["cid"]
                if cid in which[a] or cid not in by_id or obs["dual"] != by_id[cid]["passed"]:
                    raise ValueError("Changed observed eligibility")
                which[a].append(cid)
        costs.append(
            dict(
                **policy,
                wave=wave,
                terminal=terminal,
                novel=len(new),
                full=2 * len(new),
                primary_first=sum(len(d["observed"]) for d in primary.values()),
                adaptive_order=sum(len(d["observed"]) for d in chosen.values()),
            )
        )
    if set(by_id) != set(population) - {"c0000"}:
        raise ValueError("Lost candidate")
    if eligible:
        checks = compare(
            root,
            task,
            {k: population[k] for k in ["c0000", *sorted(eligible)]},
            TIEBREAK,
            workers,
            True,
        )
        for cid, values in checks.items():
            scores[cid].update(values)
    locked = {}
    for a in ARMS:
        ranking = nominate([k for k in which[a] if k in eligible], scores, population, threshold)
        if ranking != submission[a]:
            raise ValueError("Changed ranking or locked candidate")
        locked[a] = ranking["selected"]
    summary = dict(
        format="ligopt-terminal-order-audit-1",
        protocol=sha256(root / "protocol.json"),
        lock=sha256(root / "lock.json"),
        threshold=threshold,
        waves=costs,
        dual=sorted(eligible),
        skipped=sorted(saved),
        locked=locked,
        new_dockings=0,
        api_requests=0,
        scope="Post hoc cost replay with all earlier training observations, proposals and comparisons fixed. Only last-wave AND screening can stop at a failed test. No inference of the missing score. Full diagnostics and future retraining still require both results.",
    )
    return summary, by_id


def build(root, source, dest, workers, audit):
    if (
        any(p == dest or p in dest.parents for p in (root, source))
        or dest.is_symlink()
        or (dest.exists() and not audit)
    ):
        raise ValueError("Choose a new output outside the source studies")
    result, decisions = replay(root, source, workers)
    with tempfile.TemporaryDirectory(dir=dest.parent) as d:
        out = Path(d) / "export"
        out.mkdir()
        with (out / "order.csv").open("w", newline="") as fp:
            header = ["cid", "wave", "first", "count", "primary", "second", "passed"]
            writer = csv.DictWriter(fp, fieldnames=header)
            writer.writeheader()
            for cid, entry in sorted(decisions.items()):
                values = entry["observed"]
                writer.writerow(
                    dict(
                        cid=cid,
                        wave=entry["wave"],
                        first=next(iter(values)),
                        count=len(values),
                        **values,
                        passed=entry["passed"],
                    )
                )
        result["csv"] = sha256(out / "order.csv")
        if audit:
            freeze(dest / "results.json", result, audit=True)
            if sha256(dest / "order.csv") != result["csv"]:
                raise ValueError("Changed order audit")
        else:
            write_json(out / "results.json", result)
            out.rename(dest)
    print(
        "VERIFIED",
        len(decisions),
        "novel structures",
        len(result["skipped"]),
        "terminal evaluations avoidable in replay",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "refine", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    build(
        args.run.resolve(), args.refine.resolve(), args.output.resolve(), args.workers, args.audit
    )
