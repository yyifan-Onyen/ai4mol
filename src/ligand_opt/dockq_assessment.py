"""DockQ small-molecule LRMSD for saved Vina poses on a specified receptor chain."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import gemmi
from rdkit import Chem

from .chemistry import molecule
from .reassessment import finished_run
from .utils import sha256, write_json


def complex_pdb(receptor_lines, atoms, ligand_chain):
    # DockQ intersects atom names before its graph-based symmetry search. Both
    # complexes need the same complete name set even when predictors reorder atoms.
    counts = Counter()
    lines = [*receptor_lines, "TER"]
    for index, (element, x, y, z) in enumerate(atoms, 1):
        counts[element] += 1
        name = f"{element.upper()}{counts[element]}"
        lines.append(f"HETATM{index:5d} {name:>4s} UNL {ligand_chain}   1    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {element:>2s}")
    return "\n".join([*lines, "END", ""])


def docked_complex(receptor, ligand, smiles, ligand_chain):
    template = molecule(smiles)
    ligand = Chem.RemoveHs(ligand)
    mapping = ligand.GetSubstructMatch(template, useChirality=True)
    if len(mapping) != ligand.GetNumAtoms() or len(mapping) != template.GetNumAtoms():
        raise ValueError("DockQ requires matching heavy-atom identities")
    coords = ligand.GetConformer()
    atoms = [(ligand.GetAtomWithIdx(i).GetSymbol(), *coords.GetAtomPosition(i)) for i in mapping]
    return complex_pdb(receptor, atoms, ligand_chain)


def predicted_complex(path, smiles, chain, ligand_chain, model_chain, observed_sequence):
    structure = gemmi.read_structure(str(path))
    model = structure[0]
    proteins = [c for c in model if any(r.find_atom("CA", "*") for r in c)]
    mapped = [c for c in proteins if c.name == (model_chain or chain)]
    if not mapped and not model_chain and len(proteins) == 1:
        mapped = proteins
    if len(mapped) != 1:
        raise ValueError("Cannot identify predicted receptor chain; supply --model-chain")
    deposited = iter(gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
                     for res in mapped[0] if res.find_atom("CA", "*"))
    if not all(letter in deposited for letter in observed_sequence):
        raise ValueError("Predicted chain sequence disagrees with the selected Vina receptor chain")
    wanted = Counter(a.GetSymbol() for a in molecule(smiles).GetAtoms() if a.GetAtomicNum() > 1)
    matches = []
    for c in model:
        for residue in c:
            if residue.het_flag != "H" and residue.entity_type != gemmi.EntityType.NonPolymer:
                continue
            atoms = [(a.element.name, a.pos.x, a.pos.y, a.pos.z) for a in residue
                     if not a.element.is_hydrogen]
            if Counter(a[0] for a in atoms) == wanted:
                matches.append(atoms)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one matching ligand in {path.name}")
    # Write just the selected receptor chain with the same chain ID in both files.
    single = gemmi.Structure()
    single_model = gemmi.Model("1")
    receptor = mapped[0].clone()
    receptor.name = chain
    single_model.add_chain(receptor)
    single.add_model(single_model)
    lines = [line for line in single.make_pdb_string().splitlines() if line.startswith("ATOM  ")]
    return complex_pdb(lines, matches[0], ligand_chain)


def assess_dockq(run: Path, output: Path, chain: str, executable: str, timeout: int,
                 reassessment: Path | None = None, model_chain: str | None = None):
    task, protocol, candidates = finished_run(run)
    tool = shutil.which(executable)
    if not tool:
        raise ValueError(f"DockQ executable not found: {executable}")
    if len(chain) != 1 or not chain.isalnum() or timeout <= 0:
        raise ValueError("Specify a single alphanumeric receptor chain and a positive timeout")
    ligand_chain = "Y" if chain == "Z" else "Z"
    receptor = []
    for line in task.target.receptor_pdbqt.read_text().splitlines():
        if line.startswith("ATOM  ") and line[21] == chain:
            element = line[12:16].strip().lstrip("0123456789")[:1]
            if element and element != "H" and line.split()[-1] not in {"H", "HD", "HS"}:
                receptor.append(line[:66].ljust(76) + element.rjust(2))
    if not receptor:
        raise ValueError(f"No protein atoms for receptor chain {chain}")
    receptor.sort(key=lambda line: (int(line[22:26]), line[26]))
    observed_sequence = [gemmi.find_tabulated_residue(line[17:20].strip()).one_letter_code.upper()
                         for line in receptor if line[12:16].strip() == "CA"]
    predictions = {}
    if reassessment:
        manifest = json.loads((reassessment / "reassessment.json").read_text())
        if (manifest["status"] != "completed" or manifest["task_id"] != task.task_id
                or manifest["seed"] != protocol["seed"]
                or manifest["receptor_sha256"] != protocol["receptor_sha256"]
                or set(manifest["candidates"]) != set(candidates)):
            raise ValueError("Reassessment is incomplete or belongs to a different run")
        predictions = manifest["candidates"]
    reference = task.initial_ligand.reference_sdf
    if reference and sha256(reference) != protocol["reference_sha256"]:
        raise ValueError("Initial reference SDF has changed since docking")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"task_id": task.task_id, "method": "DockQ small-molecule LRMSD",
              "protein_chain": chain, "receptor_sha256": protocol["receptor_sha256"],
              "comparisons": [], "status": "completed"}
    try:
        for cid, smiles in candidates.items():
            poses = list(Chem.SDMolSupplier(str(run / "candidates" / cid / "poses.sdf")))
            if not poses or any(p is None for p in poses):
                raise ValueError(f"No readable docking ensemble for {cid}")
            top = docked_complex(receptor, poses[0], smiles, ligand_chain)
            pairs = []
            if cid == "c0000" and reference:
                ref = next(iter(Chem.SDMolSupplier(str(reference))), None)
                if ref is None:
                    raise ValueError("Unreadable reference SDF")
                initial_ref = docked_complex(receptor, ref, smiles, ligand_chain)
                pairs.append(("top_vs_initial_reference", top, initial_ref, None))
            if len(poses) > 1:
                second = docked_complex(receptor, poses[1], smiles, ligand_chain)
                pairs.append(("second_vs_top", second, top, None))
            if reassessment:
                row = predictions[cid]
                if row["smiles"] != smiles or row["status"] != "completed" or not row["structures"]:
                    raise ValueError(f"Reassessment does not contain matching predictions for {cid}")
                root = (reassessment / cid / "prediction").resolve()
                for index, relative in enumerate(row["structures"]):
                    path = (root / relative).resolve()
                    if not path.is_relative_to(root):
                        raise ValueError("Prediction path is outside the candidate directory")
                    model = predicted_complex(path, smiles, chain, ligand_chain, model_chain, observed_sequence)
                    pairs.append((f"prediction_{index}_vs_top", model, top, str(path)))
            for comparison, model, native, source in pairs:
                directory = output / cid / comparison
                directory.mkdir(parents=True)
                (directory / "model.pdb").write_text(model)
                (directory / "reference.pdb").write_text(native)
                mapping = chain + ligand_chain
                with (directory / "dockq.log").open("w") as log:
                    proc = subprocess.run([tool, "model.pdb", "reference.pdb", "--small_molecule",
                                           "--mapping", f"{mapping}:{mapping}", "--n_cpu", "1",
                                           "--json", "dockq.json"], cwd=directory, stdout=log,
                                          stderr=subprocess.STDOUT, timeout=timeout)
                if proc.returncode:
                    raise ValueError(f"DockQ exited {proc.returncode}; see {directory / 'dockq.log'}")
                data = json.loads((directory / "dockq.json").read_text())
                values = [v["LRMSD"] for v in data["best_result"].values() if v.get("is_het")]
                if len(values) != 1 or not math.isfinite(values[0]):
                    raise ValueError(f"No finite ligand LRMSD in {directory / 'dockq.json'}")
                report["comparisons"].append({"candidate_id": cid, "comparison": comparison,
                                              "ligand_rmsd_angstrom": values[0],
                                              **({"predicted_structure": source} if source else {})})
        if not report["comparisons"]:
            raise ValueError("No reference SDF or alternative pose available for comparison")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        report.update(status="failed", error=str(exc))
    write_json(output / "dockq_assessment.json", report)
    return report
