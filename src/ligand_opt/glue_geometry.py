"""Geometry checks for the fixed LWK scaffold. Distances are heavy-atom distances in Å."""

from __future__ import annotations

import json
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist

from .chemistry import apply_edit, assess, canonical, molecule
from .glue_inputs import sequence
from .models import Edit

GROUPS = {"F": "[*]F", "Me": "[*]C", "Cl": "[*]Cl", "OMe": "[*]OC", "CN": "[*]C#N"}
RADII = Chem.GetPeriodicTable()


def points(chain):
    return [(a, r) for r in chain for a in r if not a.element.is_hydrogen]


def xyz(atoms):
    return np.asarray([list(atom.pos) for atom, _ in atoms])


def radii(atoms):
    return np.asarray([RADII.GetRvdw(a.element.atomic_number) for a, _ in atoms])


def atom_names(mol):
    """Boltz 2.2.1 names a SMILES ligand by canonical rank *after* adding H."""
    ranks = Chem.CanonicalRankAtoms(Chem.AddHs(mol))
    return [a.GetSymbol().upper() + str(ranks[a.GetIdx()] + 1) for a in mol.GetAtoms()]


def read_pose(cif: Path, info: dict, smiles: str, *, naming=atom_names):
    model = gemmi.read_structure(str(cif))[0]
    if sorted(chain.name for chain in model) != ["A", "L", "T"]:
        raise ValueError("Wrong ternary chain identities")
    for k in ("A", "T"):
        if sequence(model[k]) != info["sequences"][k] or any(
            r.seqid.num != i for i, r in enumerate(model[k], 1)
        ):
            raise ValueError(f"Wrong {k} sequence or numbering")
    atoms = {atom.name: atom for atom, _ in points(model["L"])}
    mol = molecule(smiles)
    names = naming(mol)
    if set(atoms) != set(names) or len(points(model["L"])) != len(names):
        raise ValueError(f"Inconsistent predicted ligand atom IDs at {cif}")
    conf = Chem.Conformer(len(names))
    for i, name in enumerate(names):
        atom = atoms[name]
        coords = list(atom.pos)
        if (
            atom.element.atomic_number != mol.GetAtomWithIdx(i).GetAtomicNum()
            or not np.isfinite(coords).all()
        ):
            raise ValueError(f"Invalid predicted ligand atom {name} at {cif}")
        conf.SetAtomPosition(i, coords)
    mol.AddConformer(conf)
    check = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(check, replaceExistingTags=True)
    stereo_ok = canonical(Chem.MolToSmiles(check)) == canonical(smiles)
    return mol, points(model["A"]), points(model["T"]), stereo_ok


def heavy_map(parent, child, site):
    """Return the parent map preserving the requested attachment, including symmetric sites."""
    for match in child.GetSubstructMatches(parent, uniquify=False, useChirality=True):
        extra = sorted(set(range(child.GetNumAtoms())) - set(match))
        if not extra:
            return match, extra
        links = [
            a.GetIdx()
            for i in extra
            for a in child.GetAtomWithIdx(i).GetNeighbors()
            if a.GetIdx() in match
        ]
        if links == [match[site - 1]]:
            return match, extra
    raise ValueError("Wrong attachment or parent stereochemistry")


def grow(parent, child, match, extra, seed):
    """Embed a small substituent, lock all 31 parent heavy atoms, relax only additions/H."""
    xyz0 = parent.GetConformer().GetPositions()
    mol = Chem.AddHs(child)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError("Substituent embedding failed")
    attach = next(
        i
        for i, j in enumerate(match)
        if any(a.GetIdx() in extra for a in child.GetAtomWithIdx(j).GetNeighbors())
    )
    ring = next(r for r in parent.GetRingInfo().AtomRings() if attach in r)
    AllChem.AlignMol(mol, parent, atomMap=[(match[i], i) for i in ring])
    conf = mol.GetConformer()
    for i, idx in enumerate(match):
        conf.SetAtomPosition(idx, xyz0[i])
    mol = Chem.AddHs(Chem.RemoveHs(mol), addCoords=True)
    conf = mol.GetConformer()
    ff = AllChem.UFFGetMoleculeForceField(mol)
    for idx in match:
        ff.AddFixedPoint(idx)
    ff.Initialize()
    converged = ff.Minimize(maxIts=1000) == 0
    coords = conf.GetPositions()
    if not np.allclose(coords[list(match)], xyz0, rtol=0, atol=1e-6):
        raise ValueError("Parent moved during fixed-pose screen")
    return coords[extra], converged


def prescreen(task, poses):
    """Enumerate the five slide fragments, keeping site and structure duplicates explicit."""
    if len(poses) != 3:
        raise ValueError("Three parent poses required")
    smiles = task.initial_ligand.smiles
    parent = molecule(smiles)
    environments = [(pose, xyz(a + t), radii(a + t), xyz(t), ok) for pose, a, t, ok in poses]
    rows = []
    for atom in parent.GetAtoms():
        if atom.GetSymbol() != "C" or not atom.GetIsAromatic() or atom.GetTotalNumHs() != 1:
            continue
        site = atom.GetIdx() + 1
        for group, fragment in GROUPS.items():
            edit = Edit(
                operation="attach",
                atom_index=site - 1,
                fragment_smiles=fragment,
                rationale=f"Compare {group} at canonical parent map {site}",
            )
            product = apply_edit(smiles, edit)
            child = molecule(product)
            match, new = heavy_map(parent, child, site)
            checks = assess(product, smiles, task.constraints)
            if Chem.GetFormalCharge(child) != Chem.GetFormalCharge(parent):
                raise ValueError("Unexpected charge change")
            vdw = np.array([RADII.GetRvdw(child.GetAtomWithIdx(i).GetAtomicNum()) for i in new])
            trials = []
            for rank, (pose, protein, sizes, target, stereo_ok) in enumerate(environments):
                added, ok = grow(pose, child, match, new, 1700 + rank)
                overlap = (vdw[:, None] + sizes - cdist(added, protein)).max()
                dist = cdist(added, target).min()
                trials.append(
                    dict(
                        converged=ok,
                        parent_stereo_ok=stereo_ok,
                        max_overlap_A=round(float(overlap), 4),
                        nearest_YY1_A=round(float(dist), 4),
                        passed=bool(ok and stereo_ok and overlap <= 0.6),
                    )
                )
            passed = sum(r["passed"] for r in trials)
            rows.append(
                dict(
                    name=f"{group}@{site}",
                    site=site,
                    group=group,
                    smiles=product,
                    edit=edit.model_dump(),
                    trials=trials,
                    hits=passed,
                    violations=checks["violations"],
                    median_distance_A=float(np.median([r["nearest_YY1_A"] for r in trials])),
                    allowed=bool(checks["feasible"] and passed >= 2),
                )
            )
    # Symmetry can give the same SMILES two placements. Keep the most supported placement.
    seen = {}
    for r in sorted(rows, key=lambda x: (-x["hits"], x["median_distance_A"], x["site"])):
        if r["smiles"] in seen:
            r.update(duplicate_of=seen[r["smiles"]], allowed=False)
        elif r["allowed"]:
            seen[r["smiles"]] = r["name"]
    return rows


# Maps in the validated 31-atom reference, in canonical order. Include both carbonyl O.
ANCHOR = (1, 2, 3, 4, 5, 29, 30, 31)
THRESHOLDS = (3.5, 4.0, 4.5)


def pocket_transform(atoms, ref_chain, indices):
    """Transform the ligand by a least-squares fit on CRBN pocket C-alpha atoms only."""
    target = {r.seqid.num: list(a.pos) for a, r in atoms if a.name == "CA"}
    x = np.array([target[i] for i in indices])
    y = np.array([list(ref_chain[i - 1]["CA"][0].pos) for i in indices])
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt

    def project(coords):
        return (coords - x.mean(0)) @ rot + y.mean(0)

    return project


def align_ligand(mol, atoms, ref_chain, indices):
    return pocket_transform(atoms, ref_chain, indices)(mol.GetConformer().GetPositions())


def rmsd(x, y):
    return round(float(np.sqrt(((x - y) ** 2).sum(axis=1).mean())), 4)


def geometry_metrics(cif, data, info, smiles, site, *, naming=atom_names):
    """Apply the same positional and chemical checks across cofolding backends."""
    folder = data / "prepared"
    parent = next(iter(Chem.SDMolSupplier(str(folder / "lwk.sdf"))))
    ref_chain = gemmi.read_structure(str(folder / "crbn.cif"))[0]["A"]
    mol, a, t, stereo_ok = read_pose(cif, info, smiles, naming=naming)
    match, extra = heavy_map(parent, mol, site)
    mapped = align_ligand(mol, a, ref_chain, info["pocket_indices"])[list(match)]
    ref = parent.GetConformer().GetPositions()
    idx = np.array(ANCHOR) - 1
    anchor = rmsd(mapped[idx], ref[idx])
    coords = mol.GetConformer().GetPositions()
    da, dt = cdist(coords, xyz(a)), cdist(coords, xyz(t))
    distances = np.hstack([da, dt])
    vdw = np.array([RADII.GetRvdw(x.GetAtomicNum()) for x in mol.GetAtoms()])
    overlaps = vdw[:, None] + radii(a + t) - distances
    pocket = {a[i][1].seqid.num for i in np.where(da.min(axis=0) <= 4)[0]}
    retained = sorted(pocket.intersection(info["pocket_indices"]))
    contacted = sorted({t[j][1].seqid.num for j in np.where(dt.min(axis=0) <= 4)[0]})
    added_contacts = []
    closest = None
    new_overlap = None
    if extra:
        i, j = np.unravel_index(dt[extra].argmin(), dt[extra].shape)
        closest = dict(
            ligand_atom=naming(mol)[extra[i]],
            atom=t[j][0].name,
            residue=t[j][1].name,
            position=t[j][1].seqid.num,
            distance_A=round(float(dt[extra[i], j]), 5),
        )
        added_contacts = sorted(
            {t[j][1].seqid.num for j in np.where(dt[extra].min(axis=0) <= 4)[0]}
        )
        new_overlap = round(float(overlaps[extra].max()), 5)
    lengths = [
        np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()])
        for b in mol.GetBonds()
    ]
    tests = dict(
        stereochemistry=stereo_ok,
        bond_lengths=1.0 <= min(lengths) and max(lengths) <= 2.1,
        protein_ligand_separation=distances.min() >= 2.0,
        anchor_rmsd=anchor <= 2.0,
        retained_pocket=len(retained) >= 6,
        added_overlap=not extra or overlaps[extra].max() <= 0.6,
    )
    return dict(
        model=cif.name,
        stereo_ok=stereo_ok,
        anchor_rmsd_A=anchor,
        geometry_ok=all(tests.values()),
        failed_geometry_checks=[name for name, ok in tests.items() if not ok],
        min_bond_A=round(float(min(lengths)), 4),
        max_bond_A=round(float(max(lengths)), 4),
        pocket_retained=[int(i + 68) for i in retained],
        min_protein_ligand_A=round(float(distances.min()), 4),
        nearest_YY1_A=round(float(dt.min()), 4),
        yy1_4A=contacted,
        added_closest=closest,
        added_YY1_4A=added_contacts,
        added_max_overlap_A=new_overlap,
        added_within_A={str(d): bool(extra and dt[extra].min() <= d) for d in THRESHOLDS},
        anchor_atom_indices=[match[i] for i in idx],
        added_atom_indices=extra,
    )


def pose_metrics(cif, data, info, smiles, site):
    geometry = geometry_metrics(cif, data, info, smiles, site)
    mol = molecule(smiles)
    conf = json.loads(cif.with_name(f"confidence_{cif.stem}.json").read_text())
    pair = conf["pair_chains_iptm"]
    # Boltz uses one token per protein residue, followed by one per ligand heavy atom.
    n_a = len(info["sequences"]["A"])
    n_at = n_a + len(info["sequences"]["T"])
    cif_atoms = [a.name for a, _ in points(gemmi.read_structure(str(cif))[0]["L"])]
    if cif_atoms != atom_names(mol):
        raise ValueError("Ligand token order must match the Boltz SMILES atom order")
    with np.load(cif.with_name(f"pae_{cif.stem}.npz")) as npz:
        pae = npz["pae"]
    expected = n_at + mol.GetNumAtoms()
    if pae.shape != (expected, expected) or not np.isfinite(pae).all():
        raise ValueError("Unexpected PAE matrix")
    anchor_tokens = n_at + np.array(geometry["anchor_atom_indices"])
    target_tokens = n_a + np.arange(325, 331)

    def local_pae(i, j):
        return round(float(np.median(pae[np.ix_(i, j)])), 4)

    return dict(
        **geometry,
        confidence=conf["confidence_score"],
        protein_iptm=conf["protein_iptm"],
        pair_iptm={
            s: pair[str(i)][str(j)]
            for s, i, j in [("AT", 0, 1), ("TA", 1, 0), ("LT", 2, 1), ("TL", 1, 2)]
        },
        pae_anchor_to_YY1_326_331_A=local_pae(anchor_tokens, target_tokens),
        pae_YY1_326_331_to_anchor_A=local_pae(target_tokens, anchor_tokens),
    )
