"""Out-of-wave ordering of the same two historical edits using earlier targets only.

This training diagnostic keeps the fixed collector's parents, observations and second
batches as logged. It is not an end-to-end evaluation, a new release or a held-out assay.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from audit_rsi_submission import measure, save
from run_rsi_study import calibrate_one, freeze, location, verify_run

from ligand_opt.edit_policy import make_policy, rank, validate_policy
from ligand_opt.rsi_calibration import CALIBRATION_SEEDS
from ligand_opt.rsi_study import check_split, learn, lines, read, sample
from ligand_opt.utils import sha256, source_sha256

ARMS = ("cold", "single", "median", "minimum", "consensus")


def action(choice):
    return (choice["operation"], choice["atom_index"], choice["fragment_smiles"])


def order(options, prior, parent, policies, seed):
    """Use the exact parent geometry and the edit history preceding the batch."""
    if len(options) != 2 or len({action(x) for x in options}) != 2:
        raise ValueError("Expected two different choices")
    menu = {}
    for choice in options:
        op, idx, frag = action(choice)
        menu.setdefault((op, idx), []).append(frag)
    result = {}
    for k in ARMS[:-1]:
        (pick,) = rank(parent, prior, menu, 1, policies[k], seed, explore=False)
        result[k] = next(i for i, v in enumerate(options) if action(pick) == action(v))
    if result["cold"] != 0:
        raise ValueError("Historical first choice was not reproduced")
    result["consensus"] = int(all(result[k] for k in ("single", "median", "minimum")))
    return result


def fixed_opportunities(args):
    control, entry, meta, cold, policies = args
    if entry["split"] != "experience" or entry["wave"] < 2:
        raise ValueError("Only subsequent experience waves may be scored")
    folder = location(control, entry, 0)
    row = verify_run(control, entry, cold, audit=True)
    _, binding = sample(entry, folder, cold, fixed_collection=True)
    if meta != binding or row["status"] != "completed":
        raise ValueError("Expected the full frozen collector")
    unique = {r["candidate_id"]: r for r in lines(folder / "trajectory.jsonl")}
    prior = list(unique.values())
    events = [r for r in lines(folder / "decisions.jsonl") if r["stage"] == "rank_edits"]
    batches = []
    counted = 0
    for pos, event in enumerate(events, 1):
        start = event["proposals_used"] + 1
        length = len(event["choices"])
        group = prior[start : start + length]
        parent = unique[event["parent_id"]]
        if (
            start != counted + 1
            or len(group) != length
            or any(c["parent_id"] != parent["candidate_id"] for c in group)
            or [action(c["edit"]) for c in group] != [action(c) for c in event["choices"]]
            or parent["candidate_id"] not in {c["candidate_id"] for c in prior[:start]}
        ):
            raise ValueError("Inconsistent historical choice set")
        counted += length
        methods = None
        if length == 2:
            methods = order([c["edit"] for c in group], prior[:start], parent, policies, 2026)
        batches.append(
            dict(
                batch=pos,
                parent=parent["candidate_id"],
                children=[c["candidate_id"] for c in group],
                choices=methods,
            )
        )
    if counted != len(unique) - 1:
        raise ValueError("Unaccounted candidate")
    return dict(
        task_id=entry["task_id"],
        target=entry["target"],
        wave=entry["wave"],
        seal=sha256(folder / "seal.json"),
        batches=batches,
        molecules={k: v["smiles"] for k, v in unique.items()},
    )


def policies_for_wave(wave, entries, study, split_hash, parents, records):
    older = sorted([e for e in entries if e["wave"] < wave], key=lambda e: e["task_id"])
    if {e["target"] for e in older} & {e["target"] for e in entries if e["wave"] == wave}:
        raise ValueError("Learning target is also scored")
    if not older or any(e["split"] != "experience" for e in entries):
        raise ValueError("Only earlier experience waves may teach")
    single, _ = learn(
        older,
        split_hash,
        wave - 1,
        parents[: wave - 1],
        lambda e: location(study, e, e["wave"] - 1),
    )
    if single != parents[wave - 1]:
        raise ValueError("Single-seed predecessor changed")
    models = dict(cold=parents[0], single=single)
    for credit in ("median", "minimum"):
        samples = []
        lineage = []
        for e in older:
            target, meta, labels = records[e["task_id"]]
            samples.append(dict(target=target, observations=labels[credit]))
            lineage.append(dict(method=credit, **meta))
        models[credit] = make_policy(
            split_hash, wave - 1, parents[wave - 2]["sha256"], samples, lineage
        )
    return models


def collect(args):
    study, e, policy, expected = args
    result = calibrate_one(study, e, policy, True)
    if result[1] != expected:
        raise ValueError("Unknown calibration source")
    return result


def paired_scores(table, tasks, study, control, root, pool, audit):
    records = []
    jobs = []
    for item in table:
        t = item["task_id"]
        e = tasks[t]
        hot = location(study, e, e["wave"] - 1)
        cold = location(control, e, 0)
        baseline = {r["candidate_id"]: r for r in lines(cold / "trajectory.jsonl")}
        trained = {r["candidate_id"]: r for r in lines(hot / "trajectory.jsonl")}
        ids = {r["smiles"]: cid for cid, r in trained.items() if r["status"] == "ok"}
        for cid, smiles in item["molecules"].items():
            x = baseline[cid]
            if x["smiles"] != smiles:
                raise ValueError("Changed fixed opportunity")
            ok = x["status"] == "ok"
            records.append(
                dict(
                    task_id=t,
                    seed=2026,
                    cid=cid,
                    score=x.get("score") if ok else None,
                    origin="fixed",
                    seal=item["seal"],
                )
            )
            if not ok:
                continue
            for seed in CALIBRATION_SEEDS:
                if smiles in ids:
                    source = (
                        study / "calibration" / t / f"seed_{seed}" / ids[smiles] / "docking.json"
                    )
                    y = read(source)
                    records.append(
                        dict(
                            task_id=t,
                            seed=seed,
                            cid=cid,
                            score=y["score"] if y["status"] == "ok" else None,
                            origin="calibration",
                            source_id=ids[smiles],
                            sha256=sha256(source),
                        )
                    )
                else:
                    jobs.append((root, e, seed, cid, smiles, audit))
    print("Existing", len(records), "additional", len(jobs), flush=True)
    for i, r in enumerate(pool.map(measure, jobs), 1):
        records.append(dict(**r, origin="supplement"))
        if i % 30 == 0:
            print("verified", i, "/", len(jobs), flush=True)
    if len({(r["task_id"], r["cid"], r["seed"]) for r in records}) != len(records):
        raise ValueError("Repeated measurement")
    return records


def metrics(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    targets = sorted({r["target"] for r in valid})
    result = dict(pairs=len(rows), missing=len(rows) - len(valid), targets=len(targets), arms={})
    if not valid:
        return result
    for arm in ARMS:
        gains = [r["gain" + str(r[arm])] for r in valid]
        delta = [x - r["gain0"] for x, r in zip(gains, valid, strict=True)]
        average = mean(
            mean(d for d, r in zip(delta, valid, strict=True) if r["target"] == t) for t in targets
        )
        result["arms"][arm] = dict(
            changed=sum(r[arm] for r in valid),
            wins=sum(round(d, 6) > 0 for d in delta),
            losses=sum(round(d, 6) < 0 for d in delta),
            mean_gain=round(mean(gains), 6),
            macro_change=round(average, 6),
            positive_worst_gain=sum(x > 0 for x in gains),
            above_margin=sum(x >= 0.5 for x in gains),
        )
    return result


def compare(tables, records):
    observed = {(r["task_id"], r["seed"], r["cid"]): r["score"] for r in records}
    output = []
    for item in tables:
        t = item["task_id"]
        for group in item["batches"]:
            parent = group["parent"]
            ids = group["children"]
            row = dict(
                task_id=t,
                target=item["target"],
                wave=item["wave"],
                batch=group["batch"],
                parent=parent,
                first=ids[0],
                second=ids[1] if len(ids) > 1 else None,
                status="ok" if group["choices"] is not None else "incomplete",
                **(group["choices"] or dict.fromkeys(ARMS)),
            )
            for j in range(2):
                vals = []
                for seed in (2026, *CALIBRATION_SEEDS):
                    parent_score = observed.get((t, seed, parent))
                    child = observed.get((t, seed, ids[j])) if j < len(ids) else None
                    value = None if None in (parent_score, child) else parent_score - child
                    row[f"delta{j}_{seed}"] = value
                    vals.append(value)
                if None in vals:
                    row["status"] = "incomplete"
                    row[f"gain{j}"] = None
                else:
                    row[f"gain{j}"] = min(vals)
            output.append(row)
    return output


def run(study, control, split, root, workers, audit):
    data = check_split(split)
    entries = sorted(
        [r for r in data["entries"] if r["split"] == "experience"], key=lambda r: r["task_id"]
    )
    protocol = read(study / "protocol.json")
    if (
        protocol["engine_sha256"] != source_sha256()
        or sha256(split) != protocol["split_sha256"]
        or read(control / "protocol.json")["main"] != sha256(study / "protocol.json")
        or data["seed"] != 2026
    ):
        raise ValueError("Unmatched inputs")
    rolling = read(study / "calibration.json")["inputs"]
    fixed = {r["task_id"]: r for r in read(control / "experience.json")["inputs"]}
    inputs = {r["task_id"]: r for r in entries}
    if [r["task_id"] for r in rolling] != list(inputs) or set(fixed) != set(inputs):
        raise ValueError("Incomplete training cohort")
    waves = max(e["wave"] for e in entries)
    if waves < 2:
        raise ValueError("Expected prior experience")
    plan = dict(
        format="rsi-transfer-1",
        engine=source_sha256(),
        drivers={
            n: sha256(Path(__file__).with_name(n))
            for n in ["audit_rsi_submission.py", "audit_rsi_transfer.py", "run_rsi_study.py"]
        },
        study=sha256(study / "protocol.json"),
        fixed=sha256(control / "experience.json"),
        calibration=sha256(study / "calibration.json"),
        seeds=[2026, *CALIBRATION_SEEDS],
        rules=list(ARMS),
        primary="First pair per task, target-equal change in worst parent-relative gain from v0",
        secondary="All complete pairs conditional on the logged parents. Keep incomplete counts.",
        scope="Post-hoc training only. Earlier targets teach. Same frozen action pairs in subsequent waves.",
        api_requests=0,
    )
    freeze(root / "protocol.json", plan, audit=audit)
    parents = [validate_policy(read(study / f"policies/v{i}.json")) for i in range(waves)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(
            zip(
                inputs,
                pool.map(
                    collect,
                    [
                        (study, e, parents[e["wave"] - 1], meta)
                        for e, meta in zip(entries, rolling, strict=True)
                    ],
                ),
                strict=True,
            )
        )
        models = {
            str(w): policies_for_wave(w, entries, study, sha256(split), parents, results)
            for w in range(2, waves + 1)
        }
        tables = list(
            pool.map(
                fixed_opportunities,
                [
                    (control, e, fixed[e["task_id"]], parents[0], models[str(e["wave"])])
                    for e in entries
                    if e["wave"] >= 2
                ],
            )
        )
        freeze(
            root / "lock.json",
            dict(models=models, opportunities=tables, plan=sha256(root / "protocol.json")),
            audit=audit,
        )
        records = paired_scores(tables, inputs, study, control, root, pool, audit)
    freeze(root / "workers.json", records, audit=audit)
    out = compare(tables, records)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    table_hash = save(root, "pairs.csv", buf.getvalue(), audit)
    report = dict(
        primary=metrics([r for r in out if r["batch"] == 1]),
        all_pairs=metrics(out),
        waves={
            str(w): metrics([r for r in out if r["wave"] == w and r["batch"] == 1])
            for w in range(2, waves + 1)
        },
        sources={
            k: sum(r["origin"] == k for r in records)
            for k in ["fixed", "calibration", "supplement"]
        },
        api_requests=0,
        lock=sha256(root / "lock.json"),
        workers=sha256(root / "workers.json"),
        csv=table_hash,
    )
    freeze(root / "results.json", report, audit=audit)
    print("VERIFIED", report["primary"], report["sources"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("study", "control", "split", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Normal Python assertion checks required")
    root = args.output.resolve()
    if not args.audit:
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("r" if args.audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            args.study.resolve(),
            args.control.resolve(),
            args.split.resolve(),
            root,
            args.workers,
            args.audit,
        )
