"""Control for total experience. Collect every wave with v0, fit once, never select this arm."""

from __future__ import annotations

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_rsi_study import execute, freeze, location

from ligand_opt.edit_policy import load_policy, make_policy
from ligand_opt.rsi_results import selection_history
from ligand_opt.rsi_study import aggregate, check_split, read, sample
from ligand_opt.utils import sha256, source_sha256


def check_decision(study, parent, data):
    """Validate the main decision before the independent comparator can touch reserved inputs."""
    decision = read(study / "selection.json")
    validation = read(study / "validation.json")
    arms = parent["arms"]
    policies = [load_policy(study / f"policies/v{v}.json") for v in arms]
    if (
        decision["validation_sha256"] != sha256(study / "validation.json")
        or decision["policy_hashes"] != [p["sha256"] for p in policies]
        or type(decision["selected"]) is not int
        or decision["selected"] not in arms
        or decision["policy"] != policies[decision["selected"]]["sha256"]
    ):
        raise ValueError("Invalid validation decision")
    tasks = {e["task_id"]: e["target"] for e in data["entries"] if e["split"] == "validation"}
    totals = {}
    if len(validation["rows"]) != len(tasks) * len(arms):
        raise ValueError("Incomplete validation population")
    for version, policy in zip(arms, policies, strict=True):
        rows = [r for r in validation["rows"] if r["version"] == version]
        if (
            len(rows) != len(tasks)
            or {r["task_id"]: r["target"] for r in rows} != tasks
            or any(r["split"] != "validation" or r["policy"] != policy["sha256"] for r in rows)
            or aggregate(rows) != validation["totals"][str(version)]["molgenbench"]
        ):
            raise ValueError("Wrong validation cohort or policy")
        totals[f"v{version}"] = validation["totals"][str(version)]["molgenbench"]
    selection_history(totals, decision, arms)


def compare(study, split, root, stage, workers):
    audit = stage == "audit"
    parent = read(study / "protocol.json")
    data = check_split(split)
    split_hash = sha256(split)
    if (
        split_hash != parent["split_sha256"]
        or data["seed"] != parent["seed"]
        or parent["seed"] != 2026
        or parent["engine_sha256"] != source_sha256()
        or parent["driver_sha256"] != sha256(Path(__file__).with_name("run_rsi_study.py"))
    ):
        raise ValueError("Wrong paired study")
    reference = study / "cache"
    cache = root / "cache"
    if not cache.exists() and not audit:
        cache.symlink_to(reference, target_is_directory=True)
    if not reference.is_dir() or cache.resolve() != reference.resolve():
        raise ValueError("Expected only the shared read-through docking cache")
    freeze(
        root / "protocol.json",
        dict(
            format="rsi-fixed-collection-1",
            split=split_hash,
            main=sha256(study / "protocol.json"),
            source=source_sha256(),
            driver=sha256(Path(__file__)),
            runner=sha256(Path(__file__).with_name("run_rsi_study.py")),
            purpose="Fit once from the same experience tasks collected with v0 throughout. "
            "Compare against the final rolling collection policy with the same menu, exploration and score caps. "
            "Not a candidate in validation selection. No tuning on reserved.",
        ),
        audit=audit,
    )
    cold = make_policy(split_hash)
    if cold != read(study / "policies/v0.json"):
        raise ValueError("Mismatched starting policy")
    examples = [r for r in data["entries"] if r["split"] == "experience"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if stage not in ("train", "audit") and not (root / "policy.json").is_file():
            raise ValueError("Train the static collector first")
        rows = execute(root, examples, cold, pool, audit or stage == "evaluate")
        batch, lineage = [], []
        for entry in sorted(examples, key=lambda x: x["task_id"]):
            obs, meta = sample(entry, location(root, entry, 0), cold, fixed_collection=True)
            batch.append(obs)
            lineage.append(meta)
        fitted = make_policy(split_hash, 1, cold["sha256"], batch, lineage)
        freeze(
            root / "experience.json",
            dict(inputs=lineage, totals=aggregate(rows), rows=rows),
            audit=audit,
        )
        freeze(root / "policy.json", fitted, audit=audit)
        print("FIXED", fitted["tasks"], fitted["observations"], fitted["sha256"], flush=True)
        if stage == "train":
            return
        if not (study / "selection.json").exists():
            raise ValueError(
                "The primary validation decision must be locked before control evaluation"
            )
        check_decision(study, parent, data)
        for role in ("validation", "reserved"):
            items = [r for r in data["entries"] if r["split"] == role]
            values = execute(root, items, fitted, pool, audit)
            totals = {
                ds: aggregate([r for r in values if r["dataset"] == ds])
                for ds in sorted({e["dataset"] for e in items})
            }
            freeze(
                root / f"{role}.json",
                dict(totals=totals, rows=values, selection_sha256=sha256(study / "selection.json")),
                audit=audit,
            )
            print("SUMMARY", role, totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate", "audit"])
    for name in ["study", "split", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    a = parser.parse_args()
    root = a.output.resolve()
    if a.stage != "audit":
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("r" if a.stage == "audit" else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(a.study.resolve(), a.split.resolve(), root, a.stage, a.workers)
