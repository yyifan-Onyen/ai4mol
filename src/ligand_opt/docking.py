from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

from .chemistry import canonical, molecule
from .models import Task
from .utils import redact, write_json


def receptor_atoms(path: Path) -> tuple[np.ndarray, list[str]]:
    coords, residues = [], []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line.split()[-1] in {"H", "HD", "HS"}:
            continue
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError as exc:
            raise ValueError("Malformed receptor coordinates") from exc
        coords.append(xyz)
        residues.append(f"{line[21].strip()}:{line[17:20].strip()}{line[22:27].strip()}")
    if not coords:
        raise ValueError("Prepared receptor contains no heavy atoms")
    return np.asarray(coords), residues


def pocket_context(task: Task) -> dict:
    coords, residues = receptor_atoms(task.target.receptor_pdbqt)
    center = np.asarray(task.target.pocket.center)
    half_size = np.asarray(task.target.pocket.size) / 2
    selected = np.all(np.abs(coords - center) <= half_size, axis=1)
    return {
        "name": task.target.name,
        "pocket": task.target.pocket.model_dump(),
        "residues_in_box": sorted(set(np.asarray(residues)[selected].tolist())),
    }


def geometric_contacts(mol: Chem.Mol, receptor: Path) -> dict:
    coords, residues = receptor_atoms(receptor)
    heavy = Chem.RemoveHs(mol)
    canonical_mol = molecule(canonical(Chem.MolToSmiles(heavy)))
    mapping = heavy.GetSubstructMatch(canonical_mol, useChirality=True)
    if len(mapping) != heavy.GetNumAtoms():
        raise ValueError("Could not map docked atoms to the canonical SMILES atom table")
    ligand_coords = np.asarray(heavy.GetConformer().GetPositions())[list(mapping)]
    distances = np.linalg.norm(ligand_coords[:, None, :] - coords[None, :, :], axis=2)
    nearby = []
    for residue in sorted(set(residues)):
        indices = [i for i, name in enumerate(residues) if name == residue]
        block = distances[:, indices]
        if float(block.min()) <= 4:
            nearby.append(
                {
                    "residue": residue,
                    "min_distance_angstrom": round(float(block.min()), 3),
                    "heavy_atom_pairs_within_4A": int((block <= 4).sum()),
                }
            )
    nearby.sort(key=lambda entry: entry["min_distance_angstrom"])
    atom_geometry = []
    for index, distances_to_protein in enumerate(distances):
        nearest = int(np.argmin(distances_to_protein))
        atom_geometry.append(
            {
                "ligand_atom_index": index,
                "element": canonical_mol.GetAtomWithIdx(index).GetSymbol(),
                "nearest_residue": residues[nearest],
                "nearest_distance_angstrom": round(float(distances_to_protein[nearest]), 3),
                "protein_heavy_atoms_within_4A": int((distances_to_protein <= 4).sum()),
            }
        )
    return {
        "distance_contacts": nearby[:20],
        "ligand_atom_geometry": atom_geometry,
        "heavy_atom_pairs_below_1_5A": int((distances < 1.5).sum()),
        "note": "Distance-based geometric diagnostics; not hydrogen-bond or affinity assignments",
    }


def _embed(mol, seed):
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    parameters.enforceChirality = True
    return AllChem.EmbedMolecule(mol, parameters)


def _verify_recovery(mol, smiles, status):
    if status != 0 or not mol.GetConformer().Is3D() or not np.isfinite(
        mol.GetConformer().GetPositions()
    ).all():
        raise ValueError("Unconverged or invalid fallback geometry")
    check = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    if Chem.MolToSmiles(Chem.RemoveHs(check)) != canonical(smiles):
        raise ValueError("Fallback geometry changed molecular identity or stereochemistry")


def prepare_ligand(smiles: str, seed: int, directory: Path, *, fallback=None) -> str:
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = Chem.AddHs(molecule(smiles))
    recovered = _embed(mol, seed) != 0
    if recovered:
        if fallback != "heavy_first":
            raise ValueError("3D conformer generation failed")
        # One opt-in second initialization only. Never choose conformers by docking score,
        # relax stereochemistry, change the seed, or extend the worker's timeout.
        record = dict(primary="explicit_h", fallback=fallback, seed=seed,
                      trigger="embedding_failed", status="attempted")
        write_json(directory / "preparation.json", record)
        heavy = molecule(smiles)
        if _embed(heavy, seed) != 0:
            raise ValueError("3D conformer generation failed for both initializations")
        mol = Chem.AddHs(heavy, addCoords=True)
    if AllChem.MMFFHasAllMoleculeParams(mol):
        status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        status = AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    else:
        raise ValueError("No complete MMFF or UFF parameters for this ligand")
    if recovered:
        _verify_recovery(mol, smiles, status)
        write_json(directory / "preparation.json", dict(record, status="geometry_verified"))
    with Chem.SDWriter(str(directory / "input.sdf")) as writer:
        writer.write(mol)
    setups = MoleculePreparation().prepare(mol)
    if len(setups) != 1:
        raise ValueError("Expected one ligand parameterization")
    pdbqt, success, error = PDBQTWriterLegacy.write_string(setups[0])
    if not success:
        raise ValueError("Meeko parameterization failed: " + error)
    (directory / "input.pdbqt").write_text(pdbqt)
    return pdbqt


def worker(request_path: Path) -> int:
    """Isolate native docking errors and enforce a wall-clock timeout in the parent."""
    from meeko import PDBQTMolecule, RDKitMolCreate
    from vina import Vina

    request = json.loads(request_path.read_text())
    directory = request_path.parent
    started = time.monotonic()
    try:
        task = Task.model_validate(request["task"])
        config = task.docking
        pdbqt = prepare_ligand(request["smiles"], request["seed"], directory,
                              fallback=config.conformer_fallback)
        vina = Vina(
            sf_name=config.scoring_function, cpu=config.cpu, seed=request["seed"], verbosity=0
        )
        vina.set_receptor(str(task.target.receptor_pdbqt))
        # All ligand atom types must be mapped before loading any individual ligand.
        vina.compute_vina_maps(
            center=list(task.target.pocket.center), box_size=list(task.target.pocket.size)
        )
        vina.set_ligand_from_string(pdbqt)
        vina.dock(exhaustiveness=config.exhaustiveness, n_poses=config.n_poses)
        energy = float(vina.energies(n_poses=1)[0, 0])
        if not math.isfinite(energy):
            raise ValueError("Non-finite docking energy")
        poses = vina.poses(n_poses=config.n_poses)
        (directory / "poses.pdbqt").write_text(poses)
        reconstructed = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(poses, skip_typing=True))
        if len(reconstructed) != 1 or reconstructed[0] is None:
            raise ValueError("Docked ligand could not be reconstructed")
        mol = reconstructed[0]
        if canonical(Chem.MolToSmiles(Chem.RemoveHs(mol))) != canonical(request["smiles"]):
            raise ValueError("Docked SDF identity differs from submitted ligand")
        with Chem.SDWriter(str(directory / "poses.sdf")) as writer:
            for conf in mol.GetConformers():
                writer.write(mol, confId=conf.GetId())
        with Chem.SDWriter(str(directory / "best.sdf")) as writer:
            mol.SetProp("docking_score_kcal_mol", str(energy))
            writer.write(mol, confId=mol.GetConformers()[0].GetId())
        result = {
            "status": "ok",
            "score": energy,
            "scoring_function": config.scoring_function,
            "pose_sdf": str((directory / "best.sdf").resolve()),
            "contacts": geometric_contacts(mol, task.target.receptor_pdbqt),
        }
        reference = task.initial_ligand.reference_sdf
        if reference is not None and canonical(request["smiles"]) == canonical(
            task.initial_ligand.smiles
        ):
            ref = next(iter(Chem.SDMolSupplier(str(reference), removeHs=True)), None)
            if ref is None:
                raise ValueError("Reference SDF is invalid")
            # CalcRMS measures pose differences in the receptor frame without alignment.
            result["reference_pose_rmsd_angstrom"] = float(
                rdMolAlign.CalcRMS(Chem.RemoveHs(mol), ref, maxMatches=1000)
            )
    except Exception as exc:
        result = {"status": "failed", "error": redact(str(exc)), "error_type": type(exc).__name__}
    if (directory / "preparation.json").is_file():
        result["preparation"] = json.loads((directory / "preparation.json").read_text())
    result["wall_seconds"] = time.monotonic() - started
    write_json(directory / "docking.json", result)
    return 0 if result["status"] == "ok" else 1


def dock(smiles: str, task: Task, directory: Path, seed: int) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    seed = (seed % 2147483646) + 1  # Vina's seed=0 requests nondeterministic seeding.
    request = directory / "request.json"
    write_json(request, {"smiles": smiles, "task": task.model_dump(mode="json"), "seed": seed})
    started = time.monotonic()
    environment = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY","AZURE_OPENAI_API_KEY","CODEX_API_KEY"}}
    with (directory / "worker.log").open("w") as log:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "ligand_opt.docking", str(request)],
                stdout=log,
                stderr=log,
                timeout=task.docking.timeout_seconds,
                env=environment,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "error": "docking_timeout",
                "wall_seconds": time.monotonic() - started,
            }
    result_path = directory / "docking.json"
    if not result_path.is_file():
        return {
            "status": "failed",
            "error": f"docking_worker_exit_{proc.returncode}",
            "wall_seconds": time.monotonic() - started,
        }
    result = json.loads(result_path.read_text())
    result["wall_seconds"] = time.monotonic() - started
    return result


if __name__ == "__main__":
    raise SystemExit(worker(Path(sys.argv[1])))
