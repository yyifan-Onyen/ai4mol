"""Rigid receptor sensitivity check for every primary pose of the current panel."""

from pathlib import Path

import gemmi
import numpy as np
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem
from scipy.spatial.distance import cdist
from vina import Vina

from .chemistry import canonical
from .glue_geometry import ANCHOR, RADII, heavy_map, pocket_transform, radii, read_pose, rmsd, xyz
from .utils import sha256, write_json


def local_check(data, info, task, rows, output):
    out = output / "local_check"
    p = data / "prepared"
    base = next(iter(Chem.SDMolSupplier(str(p / "lwk.sdf"))))
    ref = gemmi.read_structure(str(p / "crbn.cif"))[0]["A"]
    idx = np.array(ANCHOR) - 1
    v = Vina(sf_name="vina", cpu=2, seed=2026, verbosity=0)
    v.set_receptor(str(task.target.receptor_pdbqt))
    v.compute_vina_maps(
        center=list(task.target.pocket.center), box_size=list(task.target.pocket.size)
    )
    write_json(
        out / "protocol.json",
        dict(
            receptor=sha256(task.target.receptor_pdbqt),
            seed=2026,
            mode="CRBN rigid local optimization with YY1 projected into the same frame",
            max_anchor_A=2,
            min_distance_A=2,
            max_contact_A=4,
            max_overlap_A=0.6,
        ),
    )

    def relax(f, smi, site, folder):
        folder.mkdir(parents=True, exist_ok=True)
        mol, a, t, valid = read_pose(f, info, smi)
        project = pocket_transform(a, ref, info["pocket_indices"])
        co = project(mol.GetConformer().GetPositions())
        for i, pos in enumerate(co):
            mol.GetConformer().SetAtomPosition(i, pos)
        molh = Chem.AddHs(mol, addCoords=True)
        (setup,) = MoleculePreparation().prepare(molh)
        pdbqt, ok, error = PDBQTWriterLegacy.write_string(setup)
        if not ok:
            raise ValueError(error)
        (folder / "start.pdbqt").write_text(pdbqt)
        v.set_ligand_from_string(pdbqt)
        before = v.score()
        after = v.optimize()
        v.write_pose(str(folder / "local.pdbqt"), overwrite=True)
        (result,) = RDKitMolCreate.from_pdbqt_mol(
            PDBQTMolecule((folder / "local.pdbqt").read_text(), skip_typing=True)
        )
        result = Chem.RemoveHs(result)
        if canonical(Chem.MolToSmiles(result)) != smi:
            raise ValueError("Local optimization changed molecular identity")
        with Chem.SDWriter(str(folder / "local.sdf")) as writer:
            writer.write(result)
        mapped, extra = heavy_map(base, result, site)
        post = result.GetConformer().GetPositions()
        anchor = rmsd(post[np.array(mapped)[idx]], base.GetConformer().GetPositions()[idx])
        atoms = xyz(t)
        dt = cdist(post, project(atoms))
        extra_dist = float(dt[extra].min()) if extra else None
        ov = (
            float(
                (
                    np.array(
                        [RADII.GetRvdw(result.GetAtomWithIdx(i).GetAtomicNum()) for i in extra]
                    )[:, None]
                    + radii(t)
                    - dt[extra]
                ).max()
            )
            if extra
            else None
        )
        return dict(
            model=f.name,
            sha256=sha256(f),
            start_score=float(before[0]),
            end_score=float(after[0]),
            anchor_rmsd_A=anchor,
            closest_YY1_A=round(float(dt.min()), 4),
            added_YY1_A=round(extra_dist, 4) if extra else None,
            added_overlap_YY1_A=round(ov, 4) if extra else None,
            retained=bool(valid and anchor <= 2 and dt.min() >= 2 and ov <= 0.6 and extra_dist <= 4)
            if extra
            else None,
        )

    results = {}
    for row in rows:
        cid = row["candidate_id"]
        poses = []
        for seed, group in row["samples"].items():
            for sample in group:
                f = Path(row["paths"][seed]) / sample["model"]
                folder = out / cid / str(seed) / f.stem
                result = relax(f, row["smiles"], row["site"], folder)
                poses.append(dict(seed=seed, **result))
        results[cid] = poses
    write_json(out / "results.json", results)
    return results
