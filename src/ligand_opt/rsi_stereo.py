"""Resolve under-specified source ligands before seeing any docking result."""

from __future__ import annotations

from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.Scaffolds import MurckoScaffold

from .chemistry import molecule
from .harness_stages import unassigned_stereo
from .models import load_task
from .utils import sha256


def variants(smiles):
    mol = molecule(smiles)
    if not unassigned_stereo(mol):
        return [Chem.MolToSmiles(mol)]
    if unassigned_stereo(mol) > 4:
        raise ValueError("Resolve complex input stereochemistry before freezing this study")
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=0)
    values = sorted({Chem.MolToSmiles(m) for m in EnumerateStereoisomers(mol, options=opts)})
    if not values or any(unassigned_stereo(molecule(s)) for s in values):
        raise ValueError("Stereochemistry was not completely resolved")
    return values


def expanded(source, directory: Path, *, verify=False):
    """Include *all* enumerated variants of an input or abort, without choosing by score."""
    result = []
    for entry in source:
        original = entry["initial_smiles"]
        values = variants(original)
        if values == [original]:
            result.append(entry)
            continue
        if entry["reference_sha256"] or entry["dataset"] != "dockstring":
            raise ValueError("Do not reinterpret a reference pose or primary ligand")
        path = Path(entry["path"])
        if sha256(path) != entry["task_sha256"]:
            raise ValueError("Source ligand changed")
        for i, smiles in enumerate(values, 1):
            task = load_task(path)
            name = entry["task_id"] + f"_stereo{i}"
            task.task_id = name
            task.initial_ligand.smiles = smiles
            dest = directory / (name + ".yaml")
            if verify:
                if load_task(dest) != task:
                    raise ValueError("Variant differs from declared task")
            else:
                with dest.open("x") as fp:
                    yaml.safe_dump(task.model_dump(mode="json"), fp, sort_keys=False)
            result.append(
                dict(
                    entry,
                    task_id=name,
                    source_task=entry["task_id"],
                    initial_smiles=smiles,
                    murcko=MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles),
                    path=str(dest),
                    task_sha256=sha256(dest),
                )
            )
    return result
