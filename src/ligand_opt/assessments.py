"""Read-only diagnostics for a fixed receptor and its small-molecule candidates."""
from __future__ import annotations

from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from .chemistry import canonical
from .docking import geometric_contacts


def candidate_assay(task, initial, candidate) -> dict:
    evaluated = candidate.get("status") == "ok"
    feasible = candidate.get("feasible", False)
    improvement = (initial["score"] - candidate["score"]
                   if evaluated and initial and initial.get("status") == "ok" else None)
    passes = bool(evaluated and feasible and not candidate.get("is_initial")
                  and improvement is not None and improvement >= task.min_improvement)
    return {"candidate_id": candidate["candidate_id"], "status": candidate["status"],
            "feasible": feasible, "violations": candidate.get("violations", []),
            "initial_score": initial.get("score") if initial else None,
            "candidate_score": candidate.get("score"), "scoring_function": task.docking.scoring_function,
            "improvement_kcal_mol": improvement, "required_improvement_kcal_mol": task.min_improvement,
            "passes_computational_assay": passes}


def contact_evidence(task, initial, candidate) -> dict:
    observations = {}
    for label, record in (("initial_docked", initial), ("candidate_docked", candidate)):
        if record.get("status") != "ok" or "distance_contacts" not in record.get("contacts", {}):
            raise ValueError(f"Missing evaluated contact geometry for {label}")
        observations[label] = {v["residue"] for v in record["contacts"]["distance_contacts"]}
    if task.initial_ligand.reference_sdf:
        ref = next(iter(Chem.SDMolSupplier(str(task.initial_ligand.reference_sdf))), None)
        if ref is None:
            raise ValueError("Unreadable initial reference pose")
        contacts = geometric_contacts(ref, task.target.receptor_pdbqt)
        observations["initial_reference"] = {v["residue"] for v in contacts["distance_contacts"]}
    shared = set.intersection(*observations.values())
    return {"candidate_id": candidate["candidate_id"],
            "baseline_id": initial["candidate_id"],
            "residues_by_pose": {k: sorted(v) for k, v in observations.items()},
            "shared_residues": sorted(shared),
            "gained_vs_initial_docked": sorted(observations["candidate_docked"]
                                                - observations["initial_docked"]),
            "lost_vs_initial_docked": sorted(observations["initial_docked"]
                                              - observations["candidate_docked"]),
            "definition": "Up to 20 nearest residues with a heavy atom within 4 Å per pose. "
                          "Overlapping geometry in the prepared receptor numbering."}


def pose_agreement(candidate) -> dict:
    if candidate.get("status") != "ok" or not candidate.get("pose_sdf"):
        raise ValueError("Requires a successfully docked candidate")
    path = Path(candidate["pose_sdf"]).with_name("poses.sdf")
    if not path.is_file():
        raise ValueError("Saved docking ensemble is unavailable")
    poses = list(Chem.SDMolSupplier(str(path), removeHs=True))
    if not poses or any(p is None or canonical(Chem.MolToSmiles(p)) != candidate["smiles"]
                        for p in poses):
        raise ValueError("Unreadable ensemble or inconsistent ligand identity")
    return {"candidate_id": candidate["candidate_id"], "pose_count": len(poses),
            "rmsd_to_top_pose_angstrom": [
                {"pose_rank": rank, "rmsd": rdMolAlign.CalcRMS(p, poses[0], maxMatches=1000)}
                for rank, p in enumerate(poses[1:], start=2)],
            "reference_pose_rmsd_angstrom": candidate.get("reference_pose_rmsd_angstrom"),
            "frame": "Prepared receptor coordinates; symmetry-aware heavy-atom RMSD"}
