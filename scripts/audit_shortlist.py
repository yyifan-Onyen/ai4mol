"""Assess breadth on the local development library without using docking scores."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from rdkit import DataStructs

from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.chemistry import FINGERPRINT, apply_edit, assess, canonical, molecule
from ligand_opt.funnel import edits, shortlist
from ligand_opt.target_input import catalog, prepared
from ligand_opt.utils import sha256, write_json


def measure(rows):
    fps = [FINGERPRINT.GetFingerprint(molecule(x["smiles"])) for x in rows]
    pairs = [DataStructs.TanimotoSimilarity(a, b) for a, b in combinations(fps, 2)]
    return dict(
        sites=len({r["edit"]["atom_index"] for r in rows}),
        fragments=len({r["edit"]["fragment_smiles"] for r in rows}),
        pair_similarity=mean(pairs) if pairs else None,
        parent_similarity=mean(r["similarity"] for r in rows) if rows else None,
    )


def compare(task, k):
    start = canonical(task.initial_ligand.smiles)
    seen, viable, counts = {start}, {}, Counter()
    choices = edits(start)
    for i, edit in enumerate(choices, 1):
        try:
            smiles = apply_edit(start, edit)
        except (RuntimeError, ValueError):
            counts["invalid"] += 1
            continue
        if smiles in seen:
            counts["duplicate"] += 1
            continue
        seen.add(smiles)
        props = assess(smiles, start, task.constraints)
        if not props["feasible"]:
            counts["constraint"] += 1
            continue
        cid = f"c{i:04d}"
        viable[cid] = dict(candidate_id=cid, smiles=smiles, edit=edit.model_dump(), **props)
    top = sorted(viable.values(), key=lambda x: (-x["similarity"], x["candidate_id"]))[:k]
    diverse = [viable[key] for key in shortlist(list(viable.values()), k)]
    assert len(choices) == len(viable) + sum(counts.values()) and len(top) == len(diverse)
    return dict(
        target=task.target.name,
        receptor=sha256(task.target.receptor_pdbqt),
        proposed=len(choices),
        eligible=len(viable),
        excluded=counts,
        n=len(top),
        similarity=measure(top),
        diversity=measure(diverse),
    )


def audit(root, output):
    targets = sorted(k for k, (origin, _) in catalog(root).items() if origin == "molgenbench")
    if len(targets) != 34:
        raise ValueError("Expected the local 34-target development library")
    output.mkdir(parents=True, exist_ok=False)
    rows = [compare(prepared(k, root)[0], 8) for k in targets]
    write_json(output / "per_target.json", rows)
    stats = dict(
        n=len(rows),
        full_shortlists=sum(r["n"] == 8 for r in rows),
        proposals=sum(r["proposed"] for r in rows),
        eligible=sum(r["eligible"] for r in rows),
    )
    for arm in ("similarity", "diversity"):
        stats[arm] = {}
        for key in rows[0][arm]:
            values = [r[arm][key] for r in rows if r[arm][key] is not None]
            stats[arm][key] = dict(n=len(values), median=median(values) if values else None)
    write_json(output / "summary.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_root, args.output), indent=2))
