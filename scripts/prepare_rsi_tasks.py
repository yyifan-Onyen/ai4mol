"""Freeze source-order local ligand tasks before learning. Never read any search outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml
from rdkit.Chem.Scaffolds import MurckoScaffold

from ligand_opt.benchmark_data import dockstring_tasks, molgenbench_tasks, task_profile
from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.chemistry import canonical
from ligand_opt.models import load_task
from ligand_opt.utils import sha256, versions, write_json

# The earlier development split is authoritative at target level. New series inherit its role.
# Compartments are fixed by identifiers, independent of measured affinities or docking scores.
SOURCES = {
    "molgenbench": {
        "experience": "O76074 O94925 P00915 P03372 P08254 P18031 P19793 P29274 P29476 P31749 "
        "P37231 P49137 P52732 P53779 P56817 Q15910 Q8TEK3 Q9H2K2",
        "validation": "P00374 P06239 P07900 P24941 P45452 P49841",
        "reserved": "P12931 P15145 P62942 Q00987 Q14145 Q9Y233",
    },
    # External-series stress check only. HSP90AA1 and MAPKAPK2 overlap the primary targets.
    "dockstring": {"reserved": "CA2 GBA KIT MAOB MAPK14 PGR PPARA PTGS2 PTK2"},
}
SEARCH_SEED = 2026


def order(key):
    return hashlib.sha256(("ligopt-rsi-1/" + key).encode()).hexdigest()


def prepare(root: Path, output: Path, rounds=3):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = root / "datasets/validation_pilot_v1/split.json"
    previous = json.loads(frozen.read_text())["entries"]
    roles = {(r["dataset"], r["target"]): r for r in previous}
    training = sorted(SOURCES["molgenbench"]["experience"].split(), key=order)
    waves = {name: 1 + (i * rounds) // len(training) for i, name in enumerate(training)}
    by_dataset = {}
    omissions = []
    for dataset, groups in SOURCES.items():
        selected = [t for role, line in groups.items() for t in line.split()]
        for role, line in groups.items():
            for name in line.split():
                source = roles[dataset, name]
                if source["split"] != role or source["task_sha256"] != sha256(Path(source["path"])):
                    raise ValueError("Original split or task has changed")
        directory = output / dataset
        source = root / "datasets" / dataset
        if dataset == "molgenbench":
            # Use the same strictly prepared receptor for every series. Revalidate its source.
            cache = source / "prepared/full_release_parallel_smoke/receptors"
            (directory / "receptors").mkdir(parents=True)
            for name in selected:
                for extension in ("json", "pdbqt"):
                    shutil.copyfile(
                        cache / f"{name}.{extension}",
                        directory / "receptors" / f"{name}.{extension}",
                    )
            rows, excluded = molgenbench_tasks(source, directory, selected, 5, "smoke", None)
        else:
            rows, excluded = dockstring_tasks(source, directory, selected, 3, "smoke", "train")
        by_dataset[dataset] = rows
        omissions.extend(excluded)
    entries = []
    occupied = {}
    for role in ("reserved", "validation", "experience"):
        for dataset, items in by_dataset.items():
            for item in items:
                target = item["target"]
                old = roles[dataset, target]
                if old["split"] != role:
                    continue
                if old["receptor_sha256"] != item["receptor_sha256"]:
                    raise ValueError("Receptor preparation changed")
                task = task_profile(load_task(Path(item["path"])), "agent")
                smiles = canonical(task.initial_ligand.smiles)
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
                if not scaffold or occupied.get(scaffold, role) != role:
                    omissions.append(
                        dict(task_id=task.task_id, reason="empty or cross-role scaffold")
                    )
                    continue
                occupied[scaffold] = role
                path = output / "tasks" / f"{task.task_id}.yaml"
                path.parent.mkdir(exist_ok=True)
                path.write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
                entries.append(
                    dict(
                        task_id=task.task_id,
                        dataset=dataset,
                        split=role,
                        target=target,
                        wave=waves.get(target, 0),
                        path=str(path),
                        task_sha256=sha256(path),
                        receptor_sha256=item["receptor_sha256"],
                        reference_sha256=item.get("source_reference_sha256"),
                        murcko=scaffold,
                        initial_smiles=smiles,
                        origin=item,
                    )
                )
    counts = Counter((t["dataset"], t["split"], t["wave"]) for t in entries)
    if len({e["task_id"] for e in entries}) != len(entries):
        raise ValueError("Duplicated tasks")
    manifest = dict(
        protocol="ligopt-rsi-1",
        seed=SEARCH_SEED,
        prior_split=str(frozen),
        prior_sha256=sha256(frozen),
        entries=entries,
        omitted=omissions,
        selection="First up to five feasible H2L series per target and three "
        "DOCKSTRING inputs in file order. Reserved has priority for "
        "cross-role scaffold ties. Project adaptation, not a leaderboard.",
        versions=versions(),
    )
    split = output / "split.json"
    write_json(split, manifest)
    print(
        json.dumps(
            dict(
                sha256=sha256(split),
                tasks=len(entries),
                omitted=len(omissions),
                groups={"/".join(map(str, k)): v for k, v in counts.items()},
                targets=len({e["target"] for e in entries}),
                scaffolds=len(occupied),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--rounds", type=int, choices=range(2, 19), default=3)
    args = parser.parse_args()
    prepare(args.root, args.output, args.rounds)
