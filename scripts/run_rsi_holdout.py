"""One new target panel for four locked stream policies. No training or automatic promotion."""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from check_rsi_decisions import replay
from prepare_rsi_stream import TARGETS, checked_effort, inputs, source_tasks
from rdkit.Chem.Scaffolds import MurckoScaffold
from run_rsi_stream import ARMS, compare_rows
from run_rsi_study import execute, freeze, location

from ligand_opt.benchmark_data import task_profile
from ligand_opt.chemistry import assess, canonical, molecule
from ligand_opt.edit_policy import digest, validate_policy
from ligand_opt.harness_stages import unassigned_stereo
from ligand_opt.models import Constraints, Ligand, Task, load_task
from ligand_opt.rsi_study import aggregate, checked_task, read
from ligand_opt.utils import sha256, source_sha256, versions


def schedule(earlier, experience):
    available = set(experience) - set(earlier) - {"ABL1"}
    if set(earlier) != set(TARGETS) or not set(earlier) <= set(experience) or len(available) != 11:
        raise ValueError("Unexpected source target partition")
    ordered = sorted(available, key=lambda x: digest(["replicate-stream-1", x]))
    return ordered * 3


def load_models(source):
    run = source / "run"
    prior = read(run / "protocol.json")
    result = read(run / "results.json")
    record = read(run / "wave4.json")
    lock = read(run / "before-probe-4.json")
    if (
        prior["format"] != "ligopt-stream-1"
        or source_sha256() != prior["engine"]
        or prior["versions"] != versions()
        or any(sha256(Path(__file__).with_name(k)) != v for k, v in prior["drivers"].items())
        or result["protocol"] != sha256(run / "protocol.json")
        or sha256(source / "input/inputs.json") != prior["split"]
        or result["waves"]["4"] != sha256(run / "wave4.json")
        or lock["wave"] != 4
        or record["probe"] != read(run / "probes4.json")
    ):
        raise ValueError("Use the original verified stream and frozen engine")
    models = {}
    for role, name in zip(ARMS, ["v0", "v1", "fixed3", "v3"], strict=True):
        model = read(run / "policies" / (name + ".json"))
        validate_policy(model)
        measured = record["probe"][role]
        if (
            model["sha256"] != lock["policies"][role]
            or model["split"] != prior["split"]
            or sorted(r["task_id"] for r in measured) != lock["examples"]
            or {r["policy"] for r in measured} != {model["sha256"]}
        ):
            raise ValueError("Policy not locked before the final wave")
        models[role] = model
    if len({m["sha256"] for m in models.values()}) != 4:
        raise ValueError("Duplicate policy")
    return models


def select_tasks(source, dest, audit):
    original = read(source / "input/inputs.json")
    previous = Path(original["excluded_split"])
    earlier = inputs(previous, source / "input", audit=True)
    effort = checked_effort(original["exhaustiveness"])
    if effort != read(source / "run/protocol.json")["exhaustiveness"]:
        raise ValueError("Input effort and original protocol differ")
    prior, _, used = source_tasks(previous)
    records = read(prior)["entries"]
    templates = {
        e["target"]: e
        for e in records
        if e["dataset"] == "dockstring" and e["split"] == "experience"
    }
    slots = schedule({e["target"] for e in earlier}, templates)
    receptors = {}
    for target in sorted(set(slots)):
        item = templates[target]
        path = Path(item["path"])
        receptor = load_task(path).target
        if (
            item["task_sha256"] != sha256(path)
            or target != receptor.name
            or item["receptor_sha256"] != sha256(receptor.receptor_pdbqt)
        ):
            raise ValueError("Source receptor changed")
        receptors[target] = receptor
    receptor_ids = {templates[t]["receptor_sha256"] for t in slots}
    if len(receptor_ids) != 11 or receptor_ids & {e["receptor_sha256"] for e in earlier}:
        raise ValueError("Expected new receptors only")
    used.update(t["murcko"] for t in earlier)
    records.extend(t["origin"] for t in read(previous)["entries"] if t["dataset"] == "dockstring")
    clusters = {str(e["source_cluster"]) for e in records if e.get("source_cluster") is not None}
    clusters.update(t["cluster"] for t in earlier)
    keys = {e.get("source_inchikey") for e in records} | {e["source_key"] for e in earlier}
    rows = []
    with Path(original["source"]).open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["inchikey", "smiles", "cluster", "split"]:
            raise ValueError("Expected unlabelled source")
        for n, row in enumerate(reader, 2):
            key, cluster = row["inchikey"], row["cluster"]
            if row["split"] != "train" or key in keys or not cluster or cluster in clusters:
                continue
            if not re.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
                raise ValueError("Invalid source ID")
            try:
                smi = canonical(row["smiles"])
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi)
                if (
                    not scaffold
                    or scaffold in used
                    or "." in smi
                    or unassigned_stereo(molecule(smi))
                ):
                    continue
                rule = Constraints(scaffold_smiles=scaffold)
                if not assess(smi, smi, rule)["feasible"]:
                    continue
            except (RuntimeError, ValueError):
                continue
            target = slots[len(rows)]
            task = task_profile(
                Task(
                    task_id=f"holdout_{target}_{key}",
                    target=receptors[target],
                    initial_ligand=Ligand(smiles=smi),
                    constraints=rule,
                    provenance="Unlabelled DOCKSTRING train. Fixed post-stream development check. Local Vina only.",
                ),
                "agent",
            )
            task.docking.exhaustiveness = effort
            path = dest / "tasks" / (task.task_id + ".yaml")
            content = yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False)
            if not audit and not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                tmp = path.with_suffix(".partial")
                tmp.write_text(content)
                tmp.replace(path)
            if path.is_symlink() or path.read_text() != content:
                raise ValueError("Unexpected input")
            entry = dict(
                task_id=task.task_id,
                target=target,
                split="probe",
                dataset="dockstring",
                wave=5,
                path=str(path),
                task_sha256=sha256(path),
                receptor_sha256=templates[target]["receptor_sha256"],
                reference_sha256=None,
                initial_smiles=smi,
                murcko=scaffold,
                source_key=key,
                cluster=cluster,
                line=n,
            )
            if checked_task(entry) != task:
                raise ValueError("Invalid task")
            rows.append(entry)
            used.add(scaffold)
            clusters.add(cluster)
            keys.add(key)
            if len(rows) == len(slots):
                break
    if [r["target"] for r in rows] != slots or any(
        len({e[k] for e in rows}) != len(rows)
        for k in ["task_id", "source_key", "cluster", "line", "murcko", "initial_smiles"]
    ):
        raise ValueError("Incomplete unseen panel")
    freeze(
        dest / "inputs.json",
        dict(
            format="ligopt-unseen-1",
            exhaustiveness=effort,
            scope="development_only",
            source=original["source"],
            source_sha256=original["source_sha256"],
            excluded=str(source),
            excluded_sha256=sha256(source / "input/inputs.json"),
            entries=rows,
        ),
        audit=audit,
    )
    return rows


def run(stage, source, directory, workers):
    if (
        stage not in {"plan", "run", "audit"}
        or not 1 <= workers <= 16
        or source == directory
        or source in directory.parents
        or directory in source.parents
    ):
        raise ValueError("Invalid check directory or stage")
    root = directory / "run"
    planning = stage == "plan"
    if planning:
        root.mkdir(parents=True, exist_ok=True)
    audit = stage == "audit" or (root / "results.json").exists()
    with (root / ".lock").open("a" if planning else "r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = load_models(source)
        tasks = select_tasks(source, directory / "input", not planning)
        for arm, p in models.items():
            freeze(root / "policies" / (arm + ".json"), p, audit=not planning)
        mapping = {k: p["sha256"] for k, p in models.items()}
        spec = dict(
            format="ligopt-unseen-1",
            split=sha256(directory / "input/inputs.json"),
            exhaustiveness=checked_effort(read(directory / "input/inputs.json")["exhaustiveness"]),
            earlier={
                name: sha256(source / "run" / name)
                for name in ["protocol.json", "results.json", "before-probe-4.json", "wave4.json"]
            },
            engine=source_sha256(),
            driver=sha256(Path(__file__)),
            versions=versions(),
            policies=mapping,
            seed=2026,
            paired_seeds=[2027, 2028, 2029],
            minimum=0.5,
            scope="Development only. A separate post-stream test. No model calls, policy selection, refitting or promotion.",
            objective="Use all 11 remaining experience targets except ABL1, 3 new ligands per target. Search and each of three reviews must reach 0.5. Keep failed tasks. Primary rolling vs fixed, paired mean by target with target-level bootstrap (20,000 draws, seed 30701). Report cold and first separately.",
            budget=dict(
                probes=len(tasks) * len(ARMS),
                maximum_dockings=11 * len(tasks) * len(ARMS),
                api_requests=0,
            ),
        )
        freeze(root / "protocol.json", spec, audit=not planning)
        if planning:
            print(
                "PLAN",
                len(tasks),
                "tasks",
                spec["budget"],
                "policy lock",
                sha256(root / "protocol.json"),
            )
            return
        main, control = root / "rolling", root / "fixed"
        cache = main / "cache"
        if not audit:
            cache.mkdir(parents=True, exist_ok=True)
            control.mkdir(exist_ok=True)
            if not (control / "cache").exists() and not (control / "cache").is_symlink():
                (control / "cache").symlink_to("../rolling/cache", target_is_directory=True)
        if (
            not cache.is_dir()
            or cache.is_symlink()
            or (control / "cache").resolve() != cache.resolve()
        ):
            raise ValueError("Incorrect paired cache")
        paths, cases, rows = {}, {}, []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for arm, policy in models.items():
                base = control if arm == "fixed" else main
                results = execute(base, tasks, policy, pool, audit)
                assignments = []
                for row in results:
                    folder = location(base, row, row["version"])
                    relative = folder.relative_to(root).as_posix()
                    if (
                        relative in paths
                        or row["wave"] != 5
                        or row["policy"] != mapping[arm]
                        or row["split"] != "probe"
                    ):
                        raise ValueError("Unexpected or duplicate execution")
                    paths[relative] = sha256(folder / "seal.json")
                    assignments.append(dict(**row, folder=relative))
                rows.extend(results)
                cases[arm] = assignments
                freeze(root / (arm + ".json"), assignments, audit=audit)
            replayed = list(pool.map(replay, [root / k for k in sorted(paths)]))
        totals = aggregate(rows)
        if (
            len(paths) != spec["budget"]["probes"]
            or totals["search_cost"] + totals["review_cost"] > spec["budget"]["maximum_dockings"]
            or any(totals[k] for k in ("api_requests", "tool_errors", "cached_evaluations"))
            or sum(p["calls"] for p in replayed) != totals["calls"]
        ):
            raise ValueError("Panel accounting failure")
        freeze(root / "replay.json", replayed, audit=audit)
        freeze(
            root / "results.json",
            dict(
                protocol=sha256(root / "protocol.json"),
                primary=compare_rows(cases),
                totals=totals,
                shared_workers=sum(r["shared"] for r in rows),
                seals=paths,
                replay_sha256=sha256(root / "replay.json"),
                arms={a: sha256(root / (a + ".json")) for a in ARMS},
            ),
            audit=audit,
        )
        print("VERIFIED", len(rows), "runs", totals["calls"], "MCP actions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "run", "audit"])
    parser.add_argument("--stream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY"):
        os.environ.pop(key, None)
    run(args.stage, args.stream.resolve(), args.output.resolve(), args.workers)
