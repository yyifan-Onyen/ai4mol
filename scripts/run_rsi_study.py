"""Iterate a fixed number of experience waves, calibrate on experience, then lock and test."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ligand_opt.edit_policy import digest, make_policy, validate_policy
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_calibration import CALIBRATION_SEEDS, CREDIT, calibrated_labels
from ligand_opt.rsi_search import run_local
from ligand_opt.rsi_stereo import variants
from ligand_opt.rsi_study import (
    aggregate,
    check_split,
    checked_task,
    learn,
    lines,
    metrics,
    promote,
    read,
    sample,
)
from ligand_opt.utils import sha256, source_sha256, utc_now, versions, write_json


def freeze(path, obj, *, audit=False):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Frozen record differs at {path}")
    elif audit:
        raise ValueError(f"Missing frozen record at {path}")
    else:
        tmp = path.with_name(path.name + ".partial")
        write_json(tmp, obj)
        os.replace(tmp, path)


def location(root, entry, version):
    return root / entry["split"] / f"v{version}" / entry["task_id"]


def fingerprints(folder):
    return {
        p.relative_to(folder).as_posix(): sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "seal.json"
    }


def verify_run(root, entry, policy, *, audit=False):
    folder = location(root, entry, policy["generation"])
    seal = read(folder / "seal.json")
    row = seal["row"]
    if (
        seal["sha256"] != digest([row, seal["files"]])
        or seal["files"] != fingerprints(folder)
        or row["task_id"] != entry["task_id"]
        or row["split"] != entry["split"]
        or row["policy"] != policy["sha256"]
        or row["version"] != policy["generation"]
        or row["api_requests"]
        or row["search_cost"] > 5
        or row["review_cost"] > 6
        or row["proposals"] > 12
        or row["calls"] > 48
        or read(folder / "edit_policy.json") != policy
    ):
        raise ValueError(f"Run seal, protocol or budget mismatch in {folder}")
    protocol = read(folder / "protocol.json")
    if (
        protocol["seed"] != 2026
        or protocol["source_sha256"] != source_sha256()
        or protocol["method"] != "rsi"
        or protocol["task"] != checked_task(entry).model_dump(mode="json")
        or bool(protocol.get("review_plan")) != (entry["split"] != "experience")
    ):
        raise ValueError(f"Frozen inputs changed in {folder}")
    if audit:
        results = metrics(folder)
        if not all(row[k] == v for k, v in results.items()):
            raise ValueError("Inconsistent derived outcome")
        logs = read(folder / "worker_calls.json")
        if (
            len(logs) != row["search_cost"] + row["review_cost"]
            or sum(c["cache_hit"] for c in logs) != row["shared"]
            or len({c["key"] for c in logs}) != len(logs)
        ):
            raise ValueError("Duplicate or missing worker receipt")
        task = checked_task(entry)
        engine = PairedDocking(root / "cache" / entry["split"], task, create=False)
        records = {r["candidate_id"]: r for r in lines(folder / "trajectory.jsonl")} if logs else {}
        stages = {"candidates": 2026, "trial_1": 2027, "trial_2": 2028, "trial_3": 2029}
        for log in logs:
            stage, cid = log["stage"], log["candidate"]
            seed = stages[stage]
            if cid not in records or not cid.startswith("c") or not cid[1:].isdigit():
                raise ValueError("Unknown candidate in worker receipt")
            path = folder / ("review" if stage != "candidates" else "") / stage / cid
            engine.verify(path, log, records[cid]["smiles"], task, seed)
    return row


def single(root, entry, policy, audit):
    version = policy["generation"]
    folder = location(root, entry, version)
    if (folder / "seal.json").exists() or audit:
        return verify_run(root, entry, policy, audit=audit)
    if folder.exists():
        # A killed process can leave an uncommitted directory. Preserve it, reuse sealed workers.
        target = root / "interrupted" / (folder.name + "-" + uuid.uuid4().hex)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(folder, target)
    task = checked_task(entry)
    engine = PairedDocking(root / "cache" / entry["split"], task)
    train = entry["split"] == "experience"
    try:
        run_local(
            task, folder, 2026, policy=policy, review=not train, explore=train, dock_fn=engine
        )
    except RuntimeError:
        # Preserve native worker failures in the denominator. Never demote audit failures.
        failed = folder / "review/review.json"
        if (
            train
            or not failed.exists()
            or read(failed)["status"] != "failed"
            or not any(
                c["stage"].startswith("trial_") and c["status"] == "failed" for c in engine.receipts
            )
        ):
            raise
    write_json(folder / "worker_calls.json", engine.receipts)
    row = dict(
        task_id=entry["task_id"],
        target=entry["target"],
        dataset=entry["dataset"],
        split=entry["split"],
        wave=entry["wave"],
        version=version,
        policy=policy["sha256"],
        shared=sum(x["cache_hit"] for x in engine.receipts),
        **metrics(folder),
    )
    if len(engine.receipts) != row["search_cost"] + row["review_cost"]:
        raise RuntimeError(f"Unrecorded worker failure in {folder}")
    files = fingerprints(folder)
    freeze(folder / "seal.json", dict(row=row, files=files, sha256=digest([row, files])))
    return verify_run(root, entry, policy, audit=True)


def execute(root, group, policy, pool, audit):
    validate_policy(policy)
    futures = [pool.submit(single, root, r, policy, audit) for r in group]
    rows = []
    for i, job in enumerate(as_completed(futures), 1):
        result = job.result()
        rows.append(result)
        print(
            utc_now(),
            result["split"],
            "v" + str(policy["generation"]),
            f"{i}/{len(group)}",
            result["task_id"],
            result["status"],
            "MCP",
            result["calls"],
            "dock",
            result["search_cost"] + result["review_cost"],
            "shared",
            result["shared"],
            flush=True,
        )
    rows.sort(key=lambda r: r["task_id"])
    return rows


def calibrate_one(root, entry, expected, audit):
    """Generate or rederive independent paired contrasts without opening review data."""
    if entry["split"] != "experience" or entry["wave"] != expected["generation"] + 1:
        raise ValueError("Only eligible experience can be calibrated")
    base = location(root, entry, expected["generation"])
    _, binding = sample(entry, base, expected)
    task = checked_task(entry)
    rows = {}
    if binding["status"] == "completed":
        rows = {r["candidate_id"]: r for r in lines(base / "trajectory.jsonl")}
    measured = {cid: row for cid, row in rows.items() if row["status"] == "ok"}
    folder = root / "calibration" / entry["task_id"]
    engine = PairedDocking(root / "cache" / "calibration", task, create=not audit)
    seal = folder / "seal.json"
    if not seal.exists() and not audit:
        if folder.exists():
            target = root / "interrupted" / (folder.name + "-" + uuid.uuid4().hex)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(folder, target)
        folder.mkdir(parents=True)
        for seed in CALIBRATION_SEEDS:
            for cid, row in measured.items():
                engine(row["smiles"], task, folder / f"seed_{seed}" / cid, seed)
        write_json(folder / "worker_calls.json", engine.receipts)
        freeze(seal, dict(origin=binding, files=fingerprints(folder)))
    if read(seal) != dict(origin=binding, files=fingerprints(folder)):
        raise ValueError("Calibration provenance changed")
    calls = read(folder / "worker_calls.json")
    pairs = [(seed, cid) for seed in CALIBRATION_SEEDS for cid in measured]
    if len({log["key"] for log in calls}) != len(pairs) or len(calls) != len(pairs):
        raise ValueError("Repeated or missing calibration measurements")
    extra = {seed: {} for seed in CALIBRATION_SEEDS}
    for (seed, cid), log in zip(pairs, calls, strict=True):
        path = folder / f"seed_{seed}"
        smiles = measured[cid]["smiles"]
        result = engine.verify(path / cid, log, smiles, task, seed)
        if result["status"] == "ok":
            verified_pose(
                path,
                cid,
                task.model_dump(mode="json"),
                seed,
                dict(smiles=smiles, score=result["score"]),
            )
        extra[seed][cid] = result
    record = dict(
        **binding,
        calibration_sha256=sha256(seal),
        evaluations=len(calls),
        failed=sum(c["status"] != "ok" for c in calls),
    )
    return entry["target"], record, calibrated_labels(rows, extra)


def calibrate(root, entries, policies, pool, stage):
    audit = stage == "audit"
    if stage not in ("train", "all", "audit") and not (root / "calibration.json").is_file():
        raise ValueError("Seal all training runs before validation")
    group = sorted([e for e in entries if e["split"] == "experience"], key=lambda e: e["task_id"])
    tasks = [
        pool.submit(
            calibrate_one,
            root,
            e,
            policies[e["wave"] - 1],
            audit or stage in ("reserved", "validate"),
        )
        for e in group
    ]
    results = []
    for i, future in enumerate(as_completed(tasks), 1):
        item = future.result()
        results.append(item)
        print(utc_now(), "calibration", f"{i}/{len(tasks)}", item[1]["task_id"], flush=True)
    results.sort(key=lambda item: item[1]["task_id"])
    lineage = [meta for _, meta, _ in results]
    if policies[-1]["sources"] != digest(
        [
            {
                k: v
                for k, v in meta.items()
                if k not in ("calibration_sha256", "evaluations", "failed")
            }
            for meta in lineage
        ]
    ):
        raise ValueError("Calibration does not correspond to the full learned sample")
    freeze(
        root / "calibration.json",
        dict(
            seeds=list(CALIBRATION_SEEDS),
            inputs=lineage,
            evaluations=sum(row["evaluations"] for row in lineage),
            failed=sum(row["failed"] for row in lineage),
        ),
        audit=audit,
    )
    for method in CREDIT:
        batch = [dict(target=target, observations=labels[method]) for target, _, labels in results]
        policy = make_policy(
            policies[0]["split"],
            len(policies),
            policies[-1]["sha256"],
            batch,
            [dict(method=method, **row) for row in lineage],
        )
        freeze(root / f"policies/v{len(policies)}.json", policy, audit=audit)
        print("SEALED", len(policies), method, policy["observations"], policy["sha256"], flush=True)
        policies.append(policy)


def study(root, split, stage, workers):
    data = check_split(split)
    split_hash = sha256(split)
    entries = data["entries"]
    audit = stage == "audit"
    if data["seed"] != 2026:
        raise ValueError("Wrong seed")
    if any(variants(e["initial_smiles"]) != [e["initial_smiles"]] for e in entries):
        raise ValueError("Run resolve_rsi_stereo.py before freezing unresolved inputs")
    waves = max(e["wave"] for e in entries)
    arms = list(range(waves + 1 + len(CREDIT)))
    protocol = dict(
        format="rsi-paired-study-2",
        harness_contract="full-preflight-v1",
        split_sha256=split_hash,
        engine_sha256=source_sha256(),
        driver_sha256=sha256(Path(__file__)),
        versions=versions(),
        arms=arms,
        waves=waves,
        calibration=dict(
            seeds=list(CALIBRATION_SEEDS),
            credit=list(CREDIT),
            method="Additional paired evaluations on existing training edits and their actual "
            "parents only. Use all three search seeds, omit incomplete measurements.",
        ),
        stereochemistry="All variants of unresolved external inputs, no newly ambiguous edits.",
        menu="Preflight all task constraints. Check alternative evaluated parents only if the leader has no remaining feasible edit. Require a fresh assay before submission.",
        seed=2026,
        review=[2027, 2028, 2029],
        exhaustiveness=2,
        threshold=0.5,
        objective="Improve by at least 0.5 in search and in each of three paired reviews. "
        "Count failures and baseline returns as misses. Report target macro and raw counts.",
        promotion="Advance on validation only if joint count and target macro rate both "
        "increase, target macro worst review delta does not fall, no extra failed runs, "
        "no duplicate evaluation, tool error or model request. Compare all frozen generations in order.",
        holdout="Report all frozen versions. Primary MolGenBench split, secondary "
        "DOCKSTRING stress cohort. Neither can update training, weights or selection.",
        learning="Use the chronological waves of experience only. One exploration "
        "slot per batch during collection. Equal-target ridge on task-centred search "
        "gains clipped to [-1,1]. Exclude infrastructure failures from chemical labels.",
    )
    freeze(root / "protocol.json", protocol, audit=audit)
    policies = [make_policy(split_hash)]
    freeze(root / "policies/v0.json", policies[0], audit=audit)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for wave in range(1, waves + 1):
            group = [e for e in entries if e["split"] == "experience" and e["wave"] == wave]
            if (
                stage not in ("train", "all", "audit")
                and not (root / f"policies/v{wave}.json").is_file()
            ):
                raise ValueError("Train and seal all generations first")
            rows = execute(
                root, group, policies[-1], pool, audit or stage in ("reserved", "validate")
            )
            past = [e for e in entries if e["split"] == "experience" and e["wave"] <= wave]
            policy, lineage = learn(
                past, split_hash, wave, policies, lambda e: location(root, e, e["wave"] - 1)
            )
            record = dict(
                generation=wave,
                inputs=lineage,
                rows=rows,
                totals=aggregate(rows),
                policy=policy["sha256"],
            )
            freeze(root / f"wave{wave}.json", record, audit=audit)
            freeze(root / f"policies/v{wave}.json", policy, audit=audit)
            policies.append(policy)
            print(
                "SEALED",
                wave,
                policy["tasks"],
                "tasks",
                policy["observations"],
                "labels",
                policy["sha256"],
                flush=True,
            )
        calibrate(root, entries, policies, pool, stage)
        if stage == "train":
            return
        if stage == "reserved" and not (root / "selection.json").exists():
            raise ValueError("Freeze the validation decision before reserved runs")
        for role in ("validation", "reserved"):
            cohort = [e for e in entries if e["split"] == role]
            rows = []
            totals = {}
            for version in arms:
                outcomes = execute(
                    root,
                    cohort,
                    policies[version],
                    pool,
                    audit or (stage == "reserved" and role == "validation"),
                )
                rows.extend(outcomes)
                totals[str(version)] = {
                    ds: aggregate([r for r in outcomes if r["dataset"] == ds])
                    for ds in sorted({e["dataset"] for e in cohort})
                }
                print("SUMMARY", role, version, json.dumps(totals[str(version)]), flush=True)
            freeze(root / f"{role}.json", dict(totals=totals, rows=rows), audit=audit)
            if role == "validation":
                selected = 0
                steps = []
                for version in arms[1:]:
                    accept = promote(
                        totals[str(selected)]["molgenbench"], totals[str(version)]["molgenbench"]
                    )
                    steps.append(dict(incumbent=selected, challenger=version, advance=accept))
                    if accept:
                        selected = version
                freeze(
                    root / "selection.json",
                    dict(
                        history=steps,
                        selected=selected,
                        policy=policies[selected]["sha256"],
                        validation_sha256=sha256(root / "validation.json"),
                        policy_hashes=[p["sha256"] for p in policies],
                    ),
                    audit=audit,
                )
                if stage == "validate":
                    return
    print("VERIFIED" if audit else "COMPLETE", sha256(root / "reserved.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "validate", "reserved", "all", "audit"])
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    a = parser.parse_args()
    if not __debug__:
        sys.exit("Use normal Python assertions")
    root = a.output.resolve()
    if a.stage != "audit":
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a" if a.stage != "audit" else "r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study(root, a.split.resolve(), a.stage, a.workers)
