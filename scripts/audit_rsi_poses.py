"""Recount ABL1 scaffold positions directly in receptor coordinates. No rescoring or fitting."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from rdkit import Chem
from refine_rsi_abl1 import SCREEN, measure
from rsi_offline import attach, overlay

from ligand_opt.chemistry import canonical, scaffold_query
from ligand_opt.models import Task
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def maps(mol, core):
    """Enumerate index permutations. A fitted or recentered overlay would hide a pose switch."""
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("One 3-D conformer required")
    coords = mol.GetConformer().GetPositions()
    matches = mol.GetSubstructMatches(core, uniquify=False, useChirality=True, maxMatches=4097)
    if not matches or len(matches) > 4096 or not np.isfinite(coords).all():
        raise ValueError("Missing or ambiguous scaffold mapping")
    return coords[np.asarray(matches)], matches


def deviation(a, b):
    if a.shape[1:] != b.shape[1:] or not a.size or not b.size:
        raise ValueError("Different scaffold shapes")
    # Work in bounded batches, even for highly symmetric scaffolds.
    return math.sqrt(min(float(np.min(np.mean(np.sum((x - b) ** 2, axis=-1), axis=-1))) for x in a))


def graph(mol, indices):
    return dict(
        elements=[a.GetSymbol() for a in mol.GetAtoms()],
        xyz=mol.GetConformer().GetPositions().round(4).tolist(),
        edges=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()],
        core=list(indices),
    )


def load_pose(path, smiles, core):
    (mol,) = Chem.SDMolSupplier(str(path))
    if mol is None or Chem.MolToSmiles(mol) != smiles:
        raise ValueError("Pose identity mismatch")
    arrays, indices = maps(mol, core)
    if any(set(m) != set(indices[0]) for m in indices):
        raise ValueError("Multiple distinct core embeddings")
    return mol, arrays, graph(mol, indices[0])


def cohort(root):
    proto, result = read(root / "protocol.json"), read(root / "results.json")
    task = Task.model_validate(proto["task"])
    if (
        proto["format"] not in {"abl1-paired-follow-up-1", "abl1-lineage-1"}
        or task.target.pdb_id != "1IEP"
        or proto["assets"] != PairedDocking(root / "cache", task, create=False).assets
        or proto["assets"]["reference"] != sha256(task.initial_ligand.reference_sdf)
        or proto["stages"]["primary"] != [2026, 2]
        or proto["stages"]["second"] != [2030, 2]
        or task.min_improvement != 0.5
        or task.docking.exhaustiveness != 2
        or result["workers"] != sha256(root / "workers.json")
        or result["locked"] != sha256(root / "lock.json")
        or result["exports"]["new_children.csv"] != sha256(root / "new_children.csv")
    ):
        raise ValueError("Wrong task, assets or paired protocol")
    if proto["format"] == "abl1-lineage-1":
        lock = read(root / "lock.json")
        expected = [
            *(f"wave{w}-{name}.json" for w in range(1, 5) for name in ("plan", "results")),
            "tiebreak.json",
        ]
        if (
            proto["waves"] != 4
            or lock["protocol"] != sha256(root / "protocol.json")
            or lock["inputs"] != {n: sha256(root / n) for n in expected}
        ):
            raise ValueError("Changed genealogy or submission lock")
    members = {"c0000": (canonical(task.initial_ligand.smiles), 0.0, 0.0)}
    with (root / "new_children.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        cid = r["cid"]
        pos = (r["smiles"], float(r["primary"]), float(r["second"]))
        if (
            not re.fullmatch("c[0-9]{4}", cid)
            or cid == "c0000"
            or members.setdefault(cid, pos) != pos
            or not all(math.isfinite(x) for x in pos[1:])
        ):
            raise ValueError("Inconsistent or missing paired scores")
    if (
        len(members) != result["new_children"] + 1
        or len(rows) != result["logical_proposals"]
        or len({s for s, _, _ in members.values()}) != len(members)
    ):
        raise ValueError("Wrong child population")
    return task, members


def counts(rows):
    children = [r for r in rows if r["cid"] != "c0000"]
    if not children:
        raise ValueError("Empty paired cohort")

    def stats(items):
        return dict(
            n=len(items),
            primary_pass=sum(r["gain_2026"] >= 0.5 for r in items),
            second_pass=sum(r["gain_2030"] >= 0.5 for r in items),
            both_pass=sum(min(r["gain_2026"], r["gain_2030"]) >= 0.5 for r in items),
            median_gain_2026=median(r["gain_2026"] for r in items) if items else None,
            median_gain_2030=median(r["gain_2030"] for r in items) if items else None,
        )

    return dict(
        all=stats(children),
        within_ref_2026=stats([r for r in children if r["rmsd_2026_A"] <= 2]),
        within_ref_2030=stats([r for r in children if r["rmsd_2030_A"] <= 2]),
        within_ref_both=stats(
            [r for r in children if max(r["rmsd_2026_A"], r["rmsd_2030_A"]) <= 2]
        ),
        within_each_other=stats([r for r in children if r["pair_rmsd_A"] <= 2]),
        median_pair_A=median(r["pair_rmsd_A"] for r in children),
    )


def compute(root, out, workers):
    task, members = cohort(root)
    core = scaffold_query(task.constraints)
    if core.GetNumHeavyAtoms() != 35 or core.GetNumAtoms() != 35:
        raise ValueError("Expected the 35-heavy-atom 1IEP demo core")
    _, ref, reference = load_pose(task.initial_ligand.reference_sdf, members["c0000"][0], core)
    jobs = [
        (root, task, role, cid, smi, True)
        for cid, (smi, _, _) in members.items()
        for role in SCREEN
    ]
    ledger = {(r["stage"], r["candidate"]): r for r in read(root / "workers.json")}
    values = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(measure, jobs):
            key = rec["role"], rec["cid"]
            if rec["receipt"] != ledger.get(key) or rec["score"] is None:
                raise ValueError("Missing or changed worker")
            values[key] = rec["score"]
    if [values[k, "c0000"] for k in SCREEN] != read(root / "protocol.json")["baseline"]:
        raise ValueError("Changed baseline")
    rows, structures = [], {}
    with Chem.SDWriter(str(out / "poses.sdf")) as writer:
        for cid, (smi, first, second) in sorted(members.items()):
            poses = []
            row = dict(cid=cid, smiles=smi)
            structures[cid] = {}
            for role, gain in zip(SCREEN, (first, second), strict=True):
                seed = SCREEN[role][0]
                score = values[role, cid]
                if not math.isclose(gain, values[role, "c0000"] - score, abs_tol=1e-9, rel_tol=0):
                    raise ValueError("Mismatch with original score")
                path = root / role / cid / "best.sdf"
                mol, xyz, structure = load_pose(path, smi, core)
                poses.append(xyz)
                structures[cid][str(seed)] = structure
                rmsd = deviation(xyz, ref)
                row.update(
                    {
                        f"score_{seed}": score,
                        f"gain_{seed}": round(gain, 6),
                        f"rmsd_{seed}_A": rmsd,
                        f"matches_{seed}": len(xyz),
                        f"pose_sha256_{seed}": sha256(path),
                    }
                )
                mol.SetProp("_Name", f"{cid}_{seed}")
                mol.SetProp("candidate_id", cid)
                mol.SetIntProp("seed", seed)
                mol.SetDoubleProp("core_rmsd_A", rmsd)
                mol.SetDoubleProp("gain_kcal_mol", gain)
                writer.write(mol)
            row["pair_rmsd_A"] = deviation(*poses)
            rows.append(row)
    with (out / "poses.csv").open("w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)
    summary = dict(
        format="ligopt-abl1-core-geometry-1",
        reference_sha256=sha256(task.initial_ligand.reference_sdf),
        reference_mappings=len(ref),
        core=task.constraints.scaffold_smiles,
        method="RMSD of 35 common heavy atoms in the same receptor frame. Minimum over all "
        "symmetry-equivalent mappings. No fitting, rotation, translation or reselection.",
        scope="Post hoc diagnostic. 2 A is a descriptive bin only. All original scores and gates stay frozen.",
        source={
            n: sha256(root / n)
            for n in ("protocol.json", "results.json", "new_children.csv", "workers.json")
        },
        workers_rechecked=len(values),
        new_dockings=0,
        api_requests=0,
        totals=counts(rows),
        rows=rows,
    )
    write_json(out / "analysis.json", summary)
    text = json.dumps(
        dict(**summary, structures=structures, reference=reference),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("rsi_poses.html").read_text()
    template = overlay(template, 'd.structures[cid]["2026"],d.structures[cid]["2030"]')
    (out / "index.html").write_text(
        attach(template.replace("/*DATA*/", text), out, ("poses.csv", "poses.sdf", "analysis.json"))
    )
    write_json(out / "manifest.json", {p.name: sha256(p) for p in sorted(out.iterdir())})
    return summary["totals"]


def build(root, out, workers=4, audit=False):
    if (out.exists() or out.is_symlink()) and not audit:
        raise ValueError("Use a new directory")
    if not 1 <= workers <= 32 or root == out or root in out.parents:
        raise ValueError("Use a separate directory and 1-32 workers")
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        temp = Path(scratch) / "assembled"
        temp.mkdir()
        result = compute(root, temp, workers)
        if audit:
            for f in temp.iterdir():
                if not (out / f.name).is_file() or sha256(f) != sha256(out / f.name):
                    raise ValueError(f"Changed pose export {f.name}")
        else:
            temp.rename(out)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit", action="store_true")
    opt = parser.parse_args()
    build(opt.refine.resolve(), opt.output.resolve(), opt.workers, opt.audit)
