"""Decompose training failures into generation and submission, without touching held-out outcomes.

Every originally eligible molecule is checked on the original three independent seeds. This is
a counterfactual diagnosis with extra local compute. It never replaces any submitted structure.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

from rdkit import Chem
from run_rsi_study import calibrate_one, freeze, location, verify_run

from ligand_opt.edit_policy import digest
from ligand_opt.molecular_audit import verified_pose
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_calibration import CALIBRATION_SEEDS
from ligand_opt.rsi_study import check_split, checked_task, lines, read
from ligand_opt.utils import sha256, source_sha256

CHECKS = (2027, 2028, 2029)
METHODS = ("submitted", "paired", "median", "minimum")


def choose(qualified, original):
    """Rank only molecules that already passed search. No review outcomes in this function."""
    if not qualified:
        return dict.fromkeys(METHODS)
    if original not in qualified or any(
        set(r) != {"smiles", "primary", "extra1", "extra2"} for r in qualified.values()
    ):
        raise ValueError("Missing submission or unexpected ranking fields")
    result = {"submitted": original}
    for name in METHODS[1:]:

        def key(cid, method=name):
            r = qualified[cid]
            values = [r["primary"], r["extra1"]]
            if method != "paired":
                values.append(r["extra2"])
            valid = all(v is not None for v in values)
            score = (median(values) if method == "median" else min(values)) if valid else 0
            return (not valid, -round(score, 9), -round(r["primary"], 9), cid)

        result[name] = min(qualified, key=key)
    return result


def lock_case(args):
    study, entry, calibration = args
    if entry["split"] != "experience":
        raise ValueError("Only experience tasks may be inspected")
    task = checked_task(entry)
    version = entry["wave"] - 1
    policy = read(study / f"policies/v{version}.json")
    raw = verify_run(study, entry, policy, audit=True)
    _, origin, _ = calibrate_one(study, entry, policy, True)
    if origin != calibration:
        raise ValueError("Original calibration seal changed")
    base = location(study, entry, version)
    threshold = task.min_improvement
    folder = study / "calibration" / entry["task_id"]
    case = dict(
        task_id=entry["task_id"],
        target=entry["target"],
        wave=entry["wave"],
        search=sha256(base / "seal.json"),
        calibration=origin["calibration_sha256"],
        threshold=threshold,
        status=raw["status"],
        original=raw["selected"],
        baseline=task.initial_ligand.smiles,
    )
    valid = {}
    if raw["status"] == "completed":
        mols = {r["candidate_id"]: r for r in lines(base / "trajectory.jsonl")}
        case["baseline"] = mols["c0000"]["smiles"]
        for cid, r in mols.items():
            if cid == "c0000" or r["status"] != "ok" or not r["feasible"]:
                continue
            delta = mols["c0000"]["score"] - r["score"]
            if delta < threshold:
                continue
            extra = []
            for seed in CALIBRATION_SEEDS:
                a, b = [read(folder / f"seed_{seed}" / c / "docking.json") for c in ("c0000", cid)]
                extra.append(
                    a["score"] - b["score"] if a["status"] == b["status"] == "ok" else None
                )
            valid[cid] = dict(smiles=r["smiles"], primary=delta, extra1=extra[0], extra2=extra[1])
    if bool(valid) != raw["search_pass"]:
        raise ValueError("Search gate differs from the source report")
    return dict(**case, candidates=valid, choices=choose(valid, raw["selected"]))


def measure(args):
    root, entry, seed, cid, smiles, audit = args
    task = checked_task(entry)
    key = entry["task_id"]
    folder = root / "checks" / key / f"seed_{seed}"
    path = folder / cid
    receipt = folder / f"{cid}.json"
    worker = PairedDocking(root / "cache", task, create=not audit)
    if not receipt.is_file() and not audit:
        if path.exists():
            import uuid

            tmp = root / "interrupted" / uuid.uuid4().hex
            tmp.parent.mkdir(exist_ok=True)
            path.rename(tmp)
        worker(smiles, task, path, seed)
        freeze(receipt, worker.receipts[0])
    meta = read(receipt)
    data = worker.verify(path, meta, smiles, task, seed)
    score = None
    if data["status"] == "ok":
        score = data["score"]
        verified_pose(
            folder, cid, task.model_dump(mode="json"), seed, dict(smiles=smiles, score=score)
        )
    return dict(task_id=key, seed=seed, cid=cid, score=score, receipt=meta)


def decisions(cases, results):
    # The rolling arm may use previous waves only. The ceiling is never available for selection.
    score = {(r["task_id"], r["seed"], r["cid"]): r["score"] for r in results}
    rows = []
    history = []
    detail = []
    current = "submitted"
    for wave in sorted({c["wave"] for c in cases}):

        def quality(name, prior=tuple(rows)):
            targets = {r["target"] for r in prior}
            total = sum(r[name] for r in prior)
            macro = (
                mean(mean(int(r[name]) for r in prior if r["target"] == t) for t in targets)
                if targets
                else 0
            )
            return total, round(macro, 9)

        before = current
        for challenger in METHODS:
            u, v = quality(challenger)
            x, y = quality(current)
            if u > x and v > y:
                current = challenger
        history.append(
            dict(
                wave=wave,
                prior_tasks=len(rows),
                previous=before,
                used=current,
                prior_passes={name: quality(name)[0] for name in METHODS},
            )
        )
        for c in cases:
            if c["wave"] != wave:
                continue
            t = c["task_id"]
            passed = set()
            incomplete = False
            for cid, r in c["candidates"].items():
                trials = []
                for seed in CHECKS:
                    a, b = score[t, seed, "c0000"], score[t, seed, cid]
                    trials.append(None if a is None or b is None else a - b)
                ok = all(v is not None and v >= c["threshold"] for v in trials)
                if ok:
                    passed.add(cid)
                incomplete |= None in trials
                detail.append(
                    dict(
                        task_id=t,
                        wave=wave,
                        cid=cid,
                        **r,
                        threshold=c["threshold"],
                        **{f"seed_{s}": v for s, v in zip(CHECKS, trials, strict=True)},
                        passed=ok,
                        chosen_by=" ".join(k for k, v in c["choices"].items() if v == cid),
                    )
                )
            picks = {k: v in passed for k, v in c["choices"].items()}
            rows.append(
                dict(
                    task_id=t,
                    target=c["target"],
                    wave=wave,
                    eligible=len(c["candidates"]),
                    unknown=incomplete,
                    passing=len(passed),
                    **picks,
                    rolling=picks[current],
                    rule=current,
                    ceiling=bool(passed),
                )
            )
    totals = {
        k: sum(r[k] for r in rows)
        for k in (*METHODS, "rolling", "ceiling", "unknown", "eligible", "passing")
    }
    totals.update(
        tasks=len(rows),
        no_eligible=sum(r["eligible"] == 0 for r in rows),
        choice=sum(r["eligible"] > 1 for r in rows),
        switches={
            k: sum(c["choices"][k] != c["choices"]["submitted"] for c in cases) for k in METHODS
        },
        extra_dockings={
            k: n * sum(len(c["candidates"]) + 1 for c in cases if len(c["candidates"]) > 1)
            for k, n in zip(METHODS, (0, 1, 2, 2), strict=True)
        },
    )
    return dict(totals=totals, history=history), rows, detail


def save(root, name, content, audit):
    path = root / name
    if path.is_file() or audit:
        if path.read_text() != content:
            raise ValueError("Changed diagnostic file " + name)
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)
    return sha256(path)


def export(root, cases, workers, audit):
    output, rows, detail = decisions(cases, workers)
    files = {}
    for name, items in [("tasks.csv", rows), ("candidates.csv", detail)]:
        if not items:
            continue
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        files[name] = save(root, name, buf.getvalue(), audit)
    out = io.StringIO()
    writer = Chem.SDWriter(out)
    poses = 0
    for r in detail:
        if r[f"seed_{CHECKS[0]}"] is None:
            continue
        path = root / "checks" / r["task_id"] / f"seed_{CHECKS[0]}" / r["cid"] / "best.sdf"
        (mol,) = list(Chem.SDMolSupplier(str(path)))
        if mol is None or not mol.GetConformer().Is3D():
            raise ValueError("Missing verified 3D structure")
        mol.SetProp("_Name", r["task_id"] + "_" + r["cid"])
        for k, v in r.items():
            mol.SetProp(k, str(v))
        writer.write(mol)
        poses += 1
    writer.close()
    if poses:
        files["checks.sdf"] = save(root, "checks.sdf", out.getvalue(), audit)
    manifest = dict(
        **output,
        files=files,
        poses=poses,
        calls=len(workers),
        failed=sum(r["score"] is None for r in workers),
        api_requests=0,
        lock=sha256(root / "lock.json"),
        workers=sha256(root / "workers.json"),
    )
    freeze(root / "results.json", manifest, audit=audit)
    print("VERIFIED", manifest["totals"], "calls", len(workers), "failed", manifest["failed"])


def run(root, study, split, jobs, audit):
    entries = sorted(
        [r for r in check_split(split)["entries"] if r["split"] == "experience"],
        key=lambda r: r["task_id"],
    )
    training = read(study / "calibration.json")
    protocol = read(study / "protocol.json")
    if (
        sha256(split) != protocol["split_sha256"]
        or protocol["engine_sha256"] != source_sha256()
        or training["seeds"] != list(CALIBRATION_SEEDS)
        or [r["task_id"] for r in training["inputs"]] != [r["task_id"] for r in entries]
    ):
        raise ValueError("Changed training provenance")
    plan = dict(
        format="rsi-submission-diagnosis-1",
        source=sha256(study / "protocol.json"),
        training=sha256(study / "calibration.json"),
        engine=source_sha256(),
        driver=sha256(Path(__file__)),
        helper=sha256(Path(__file__).with_name("run_rsi_study.py")),
        arms=list(METHODS),
        selection=[2026, *CALIBRATION_SEEDS],
        checks=list(CHECKS),
        endpoint="Original improvement threshold on search and each of three checks",
        scope="Post hoc experience tasks only. No change to submissions or promotion.",
        rolling="Prior waves only. Require strictly higher raw and target-equal pass rates.",
        api_requests=0,
    )
    freeze(root / "protocol.json", plan, audit=audit)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        cases = list(
            pool.map(
                lock_case, [(study, e, a) for e, a in zip(entries, training["inputs"], strict=True)]
            )
        )
        freeze(root / "lock.json", dict(protocol=digest(plan), cases=cases), audit=audit)
        table = []
        for c, e in zip(cases, entries, strict=True):
            if c["candidates"]:
                group = {
                    "c0000": c["baseline"],
                    **{k: v["smiles"] for k, v in c["candidates"].items()},
                }
                for seed in CHECKS:
                    table.extend((root, e, seed, k, smi, audit) for k, smi in group.items())
        print("LOCKED", len(cases), "tasks", len(table), "paired worker calls", flush=True)
        workers = []
        for row in pool.map(measure, table):
            workers.append(row)
            if len(workers) % 30 == 0:
                print("verified", len(workers), "/", len(table), flush=True)
    if len({v["receipt"]["key"] for v in workers}) != len(workers):
        raise ValueError("Repeated worker request")
    freeze(root / "workers.json", workers, audit=audit)
    export(root, cases, workers, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Normal Python assertion checks required")
    root = args.output.resolve()
    if not args.audit:
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("r" if args.audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.study.resolve(), args.split.resolve(), args.workers, args.audit)
