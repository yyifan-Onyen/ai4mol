"""Build a chronological development-only test from local, unlabelled DOCKSTRING train rows."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import yaml
from rdkit.Chem.Scaffolds import MurckoScaffold
from run_rsi_study import freeze

from ligand_opt.benchmark_data import task_profile
from ligand_opt.chemistry import assess, canonical, molecule
from ligand_opt.edit_policy import digest
from ligand_opt.harness_stages import unassigned_stereo
from ligand_opt.models import Constraints, Ligand, Task, load_task
from ligand_opt.rsi_study import check_split, checked_task, read
from ligand_opt.utils import sha256

# Explicit subset of the existing experience partition, separate from the ABL1 example.
TARGETS = (
    "ACHE ADRB1 AKT2 AR CASP3 CSF1R CYP2C9 CYP3A4 DPP4 EGFR F10 F2 FGFR1 HMGCR HSD11B1 "
    "IGF1R MAP2K1 MAPK1 NOS1 PARP1 PPARD REN ROCK1 THRB"
).split()
WAVES = 4
PER_ROLE = 3


def schedule():
    targets = sorted(TARGETS, key=lambda t: digest(["stream-1", t]))
    if len(set(targets)) != len(targets) or len(targets) % WAVES:
        raise ValueError("Expected equal groups of different targets")
    # Interleave source order, independently of structures and all outcomes.
    return [
        (target, 1 + i % WAVES, role)
        for _ in range(PER_ROLE)
        for role in ("probe", "experience")
        for i, target in enumerate(targets)
        if (role != "probe" or i % WAVES > 0) and (role != "experience" or i % WAVES < WAVES - 1)
    ]


def source_tasks(previous):
    original = check_split(previous)
    prior = Path(original["prior_split"])
    import json

    items = json.loads(prior.read_text())["entries"]
    cohort = {}
    for row in items:
        if row["dataset"] != "dockstring" or row["target"] not in TARGETS:
            continue
        path = Path(row["path"])
        if (
            row["split"] != "experience"
            or row["target"] in cohort
            or sha256(path) != row["task_sha256"]
        ):
            raise ValueError("Expected a frozen experience template")
        task = load_task(path)
        if (
            task.target.name != row["target"]
            or sha256(task.target.receptor_pdbqt) != row["receptor_sha256"]
        ):
            raise ValueError("Wrong receptor source")
        cohort[row["target"]] = task.target
    if set(cohort) != set(TARGETS):
        raise ValueError("Missing target")
    used = {
        MurckoScaffold.MurckoScaffoldSmiles(smiles=row["initial_smiles"])
        for row in items + original["entries"]
    }
    return prior, cohort, used


def checked_effort(value):
    if type(value) is not int or value not in (2, 4):
        raise ValueError("Expected a frozen Vina exhaustiveness of 2 or 4")
    return value


def inputs(previous, root, *, audit, exhaustiveness=None):
    """Derive and recheck every input, without reading source scores or the run directory."""
    if audit:
        recorded = read(root / "inputs.json").get("exhaustiveness")
        if recorded is None:
            raise ValueError("Use this historical stream's frozen driver to verify its inputs")
        if exhaustiveness is not None and checked_effort(exhaustiveness) != recorded:
            raise ValueError("Requested exhaustiveness differs from the frozen experiment")
        exhaustiveness = recorded
    effort = checked_effort(4 if exhaustiveness is None else exhaustiveness)
    prior, cohort, used = source_tasks(previous)
    source = prior.parents[1] / "dockstring/raw/cluster_split.tsv"
    tasks, seen, skipped = [], set(), Counter()
    slots = schedule()
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["inchikey", "smiles", "cluster", "split"]:
            raise ValueError("Expected an unlabelled source")
        for n, row in enumerate(reader, 2):
            cluster, key = row["cluster"], row["inchikey"]
            if row["split"] != "train" or not cluster or cluster in seen:
                skipped["split_or_cluster"] += 1
                continue
            if not re.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
                raise ValueError("Invalid compound ID")
            try:
                smiles = canonical(row["smiles"])
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
                if not scaffold or scaffold in used:
                    skipped["scaffold"] += 1
                    continue
                if "." in smiles or unassigned_stereo(molecule(smiles)):
                    skipped["multicomponent_or_ambiguous"] += 1
                    continue
                constraints = Constraints(scaffold_smiles=scaffold)
                if not assess(smiles, smiles, constraints)["feasible"]:
                    skipped["violations"] += 1
                    continue
            except (RuntimeError, ValueError):
                skipped["unreadable"] += 1
                continue
            target, wave, role = slots[len(tasks)]
            task = task_profile(
                Task(
                    task_id=f"stream_{target}_{key}",
                    target=cohort[target],
                    initial_ligand=Ligand(smiles=smiles),
                    constraints=constraints,
                    provenance="DOCKSTRING source train, development stream. Local Vina only.",
                ),
                "agent",
            )
            task.docking.exhaustiveness = effort
            path = root / "tasks" / (task.task_id + ".yaml")
            content = yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False)
            if not path.exists() and not audit:
                path.parent.mkdir(exist_ok=True, parents=True)
                temp = path.with_suffix(".part")
                temp.write_text(content)
                temp.replace(path)
            if path.read_text() != content:
                raise ValueError("Changed stream input")
            entry = dict(
                task_id=task.task_id,
                dataset="dockstring",
                target=target,
                path=str(path),
                task_sha256=sha256(path),
                receptor_sha256=sha256(task.target.receptor_pdbqt),
                reference_sha256=None,
                initial_smiles=smiles,
                murcko=scaffold,
                source_key=key,
                cluster=cluster,
                line=n,
                split=role,
                wave=wave,
            )
            if checked_task(entry) != task:
                raise ValueError("Inconsistent task")
            tasks.append(entry)
            used.add(scaffold)
            seen.add(cluster)
            if len(tasks) == len(slots):
                break
    validate(tasks)
    manifest = dict(
        format="ligopt-stream-1",
        exhaustiveness=effort,
        outer_split="experience",
        scope="development_only",
        source=str(source),
        source_sha256=sha256(source),
        prior_sha256=sha256(prior),
        excluded_split=str(previous),
        excluded_split_sha256=sha256(previous),
        producer=sha256(Path(__file__)),
        skipped=dict(skipped),
        entries=tasks,
    )
    freeze(root / "inputs.json", manifest, audit=audit)
    return tasks


def validate(tasks):
    if [(e["target"], e["wave"], e["split"]) for e in tasks] != schedule():
        raise ValueError("Changed time order, role, or target count")
    for field in ("task_id", "initial_smiles", "source_key", "line", "murcko", "cluster"):
        if len({e[field] for e in tasks}) != len(tasks):
            raise ValueError(f"Repeated {field} in stream")
    if len({e["receptor_sha256"] for e in tasks}) != len(TARGETS) or any(
        len({e["receptor_sha256"] for e in tasks if e["target"] == t}) != 1 for t in TARGETS
    ):
        raise ValueError("Expected a distinct receptor for every target")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--excluded-split", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--exhaustiveness", type=int, choices=[2, 4], help="Default 4, fixed for search and review"
    )
    p.add_argument("--audit", action="store_true")
    opts = p.parse_args()
    if not opts.audit:
        opts.output.mkdir(parents=True, exist_ok=False)
    tasks = inputs(
        opts.excluded_split.resolve(),
        opts.output.resolve(),
        audit=opts.audit,
        exhaustiveness=opts.exhaustiveness,
    )
    print(len(tasks), "unique inputs", Counter((t["wave"], t["split"]) for t in tasks))
