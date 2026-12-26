"""Test first and learn second on disjoint source ligands in a bounded local development stream."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_rsi_decisions import replay
from prepare_rsi_stream import WAVES, checked_effort, inputs
from run_rsi_study import execute, freeze, location

from ligand_opt.edit_policy import digest, make_policy
from ligand_opt.rsi_study import aggregate, learn, read, sample
from ligand_opt.utils import sha256, source_sha256, versions

ARMS = ("cold", "first", "fixed", "rolling")


def protocol(path, tasks):
    """Count one execution if multiple arms are the same frozen policy."""
    effort = checked_effort(read(path / "inputs.json").get("exhaustiveness"))
    train = sum(1 + (e["wave"] > 1) for e in tasks if e["split"] == "experience")
    probe = sum(2 if e["wave"] == 2 else len(ARMS) for e in tasks if e["split"] == "probe")
    return dict(
        format="ligopt-stream-1",
        split=sha256(path / "inputs.json"),
        engine=source_sha256(),
        drivers={
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "prepare_rsi_stream.py",
                "run_rsi_stream.py",
                "run_rsi_study.py",
                "check_rsi_decisions.py",
            )
        },
        versions=versions(),
        exhaustiveness=effort,
        seed=2026,
        paired_seeds=[2027, 2028, 2029],
        minimum=0.5,
        budget=dict(training=train, probes=probe, maximum_dockings=5 * train + 11 * probe),
        scope="Development-only DOCKSTRING train tasks. No automatic release. No model calls.",
        objective=f"At exhaustiveness {effort}, search gain and each of three paired review gains must reach 0.5. "
        "Count failures, compare task pairs and macro averages across future targets. "
        "Primary contrast is rolling vs fixed after the shared first update (waves 3 and 4).",
        methods=dict(
            cold="Cold start throughout.",
            first="Freeze the policy fitted after wave 1.",
            fixed="Collect all earlier experience with cold weights and refit once per prefix.",
            rolling="Collect earlier experience with the current policy and refit cumulatively.",
        ),
        feedback="Finish that wave's probe tasks before training. Learn only from separate "
        "experience searches. Never train on any probe, paired review, or source label.",
    )


def history_for(tasks, wave):
    if not 2 <= wave <= WAVES:
        raise ValueError("Probe outside the stream")
    history = [r for r in tasks if r["split"] == "experience" and r["wave"] < wave]
    probes = [r for r in tasks if r["split"] == "probe" and r["wave"] == wave]
    if not probes or {e["wave"] for e in history} != set(range(1, wave)):
        raise ValueError("Missing earlier targets or probes")
    for k in ("target", "receptor_sha256", "initial_smiles", "murcko", "cluster", "task_id"):
        if {e[k] for e in history} & {e[k] for e in probes}:
            raise ValueError(f"Future probe overlaps earlier feedback on {k}")
    return history, probes


def fixed_fit(root, tasks, split_hash, previous):
    data, bindings = [], []
    for e in sorted(tasks, key=lambda x: x["task_id"]):
        obs, binding = sample(e, location(root, e, 0), previous[0], fixed_collection=True)
        data.append(obs)
        bindings.append(binding)
    for i, p in enumerate(previous[1:], 1):
        if p["sources"] != digest([b for b in bindings if b["wave"] <= i]):
            raise ValueError("Fixed collector history changed")
    return make_policy(split_hash, len(previous), previous[-1]["sha256"], data, bindings), bindings


def compare_rows(arms):
    by_arm = {k: {r["task_id"]: r for r in rows} for k, rows in arms.items()}
    reference = by_arm["rolling"]
    if not reference or any(
        x.keys() != reference.keys() or len(x) != len(arms[k]) for k, x in by_arm.items()
    ):
        raise ValueError("Missing or duplicated task in paired comparison")
    comparison = {}
    for k, other in by_arm.items():
        counts = dict(gained=0, lost=0, same=0, different_submissions=0)
        for key, a in reference.items():
            b = other[key]
            if a["target"] != b["target"] or a["wave"] != b["wave"]:
                raise ValueError("Mismatched paired target or wave")
            counts[
                "gained"
                if a["passed"] > b["passed"]
                else "lost"
                if a["passed"] < b["passed"]
                else "same"
            ] += 1
            counts["different_submissions"] += a.get("selected_smiles") != b.get("selected_smiles")
        comparison[k] = dict(**aggregate(arms[k]), rolling_vs_this=counts)
    return comparison


def run(stage, directory, root, workers):
    if stage not in ("plan", "run", "audit") or not 1 <= workers <= 32:
        raise ValueError("Invalid local stream configuration")
    source = read(directory / "inputs.json")
    tasks = inputs(Path(source["excluded_split"]), directory, audit=True)
    spec = protocol(directory, tasks)
    lock = root / ".stream.lock"
    if stage == "plan":
        if (root / "protocol.json").exists():
            freeze(root / "protocol.json", spec, audit=True)
        active = False
        if lock.is_file():
            with lock.open("r") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    active = True
        print(
            json.dumps(
                dict(
                    **spec,
                    active=active,
                    recorded_waves=[
                        i for i in range(1, WAVES + 1) if (root / f"wave{i}.json").exists()
                    ],
                ),
                indent=2,
            )
        )
        return
    audit = stage == "audit"
    if not audit:
        root.mkdir(parents=True, exist_ok=True)
    with lock.open("r" if audit else "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(root / "protocol.json", spec, audit=audit)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            study(root, tasks, spec, pool, audit)


def study(root, tasks, spec, pool, audit):
    main, control = root / "rolling", root / "fixed"
    cache = main / "cache"
    if not audit:
        cache.mkdir(parents=True, exist_ok=True)
        control.mkdir(exist_ok=True)
        if not (control / "cache").is_symlink() and not (control / "cache").exists():
            (control / "cache").symlink_to("../rolling/cache", target_is_directory=True)
    if not cache.is_dir() or (control / "cache").resolve() != cache.resolve():
        raise ValueError("Expected the shared cache for the two collectors")
    split = spec["split"]
    cold = make_policy(split)
    rolling, fixed = [cold], [cold]
    freeze(root / "policies/v0.json", cold, audit=audit)
    paths = {}
    cases = {k: [] for k in ARMS}
    records = []

    def batch(base, group, policy):
        rows = execute(base, group, policy, pool, audit)
        for e in group:
            folder = location(base, e, policy["generation"])
            relative = folder.relative_to(root).as_posix()
            if relative in paths:
                raise ValueError("Repeated physical experiment")
            paths[relative] = sha256(folder / "seal.json")
        records.extend(rows)
        return [
            dict(**r, folder=location(base, r, r["version"]).relative_to(root).as_posix())
            for r in rows
        ]

    for wave in range(1, WAVES + 1):
        record = dict(wave=wave)
        if wave > 1:
            history, probes = history_for(tasks, wave)
            if rolling[-1]["tasks"] != len(history) or fixed[-1]["tasks"] != len(history):
                raise ValueError("Unexpected feedback volume")
            models = dict(cold=cold, first=rolling[1], fixed=fixed[-1], rolling=rolling[-1])
            freeze(
                root / f"before-probe-{wave}.json",
                dict(
                    wave=wave,
                    examples=sorted(t["task_id"] for t in probes),
                    policies={k: v["sha256"] for k, v in models.items()},
                    history=sorted(t["task_id"] for t in history),
                ),
                audit=audit,
            )
            measured = {}
            results = {}
            for label, policy in models.items():
                key = policy["sha256"]
                if key not in measured:
                    measured[key] = batch(control if label == "fixed" else main, probes, policy)
                results[label] = measured[key]
                cases[label].extend(results[label])
            record.update(probe=results, comparison=compare_rows(results))
            freeze(root / f"probes{wave}.json", record["probe"], audit=audit)
        if wave < WAVES:
            train = [t for t in tasks if t["wave"] == wave and t["split"] == "experience"]
            history, _ = history_for(tasks, wave + 1)
            adaptive = batch(main, train, rolling[-1])
            constant = adaptive if wave == 1 else batch(main, train, cold)
            growing, origins = learn(
                history, split, wave, rolling, lambda e: location(main, e, e["wave"] - 1)
            )
            baseline, bindings = fixed_fit(main, history, split, fixed)
            if wave == 1 and baseline != growing:
                raise ValueError("First training populations differ")
            freeze(root / f"policies/v{wave}.json", growing, audit=audit)
            freeze(root / f"policies/fixed{wave}.json", baseline, audit=audit)
            rolling.append(growing)
            fixed.append(baseline)
            record.update(
                rolling=adaptive, fixed=constant, rolling_inputs=origins, fixed_inputs=bindings
            )
        freeze(root / f"wave{wave}.json", record, audit=audit)
        print("SEALED", wave, len(paths), flush=True)

    costs = spec["budget"]
    totals = aggregate(records)
    if (
        len(paths) != costs["training"] + costs["probes"]
        or totals["search_cost"] + totals["review_cost"] > costs["maximum_dockings"]
        or any(totals[k] for k in ("api_requests", "cached_evaluations", "tool_errors"))
    ):
        raise ValueError("Run count, budget or tool integrity failure")
    replayed = list(pool.map(replay, [root / k for k in sorted(paths)]))
    if sum(r["calls"] for r in replayed) != totals["calls"]:
        raise ValueError("Incomplete tool replay")
    freeze(root / "replay.json", replayed, audit=audit)
    final = dict(
        protocol=sha256(root / "protocol.json"),
        all_probes=compare_rows(cases),
        primary=compare_rows({k: [r for r in rows if r["wave"] >= 3] for k, rows in cases.items()}),
        totals=totals,
        shared_workers=sum(r["shared"] for r in records),
        seals=paths,
        replay_sha256=sha256(root / "replay.json"),
        waves={str(w): sha256(root / f"wave{w}.json") for w in range(1, WAVES + 1)},
    )
    freeze(root / "results.json", final, audit=audit)
    print("VERIFIED", len(paths), "runs and", totals["calls"], "MCP actions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run", "audit"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=4)
    args = parser.parse_args()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY"):
        os.environ.pop(key, None)
    run(args.stage, args.inputs.resolve(), args.output.resolve(), args.workers)
