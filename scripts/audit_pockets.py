"""Internal site localization diagnostic. Never use the reference to pick a prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from rdkit import Chem

from ligand_opt import target_input
from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.docking import receptor_atoms
from ligand_opt.target_input import catalog, cavity_candidates
from ligand_opt.utils import sha256, utc_now, write_json

METHODS = ("centroid", "peak6", "density9")
DRAW_SEED = 20261222


def split(keys):
    ordered = sorted(
        keys, key=lambda k: hashlib.sha256(("single-input-20261222:" + k).encode()).digest()
    )
    dev = ["P24941", "P53779"]
    dev += [k for k in ordered if k not in dev][:10]
    return {"dev": dev, "hold": [k for k in ordered if k not in dev]}


def predict(item):
    key, entry = item
    path = Path(entry["path"])
    if sha256(path) != entry["task_sha256"]:
        raise ValueError("Task changed")
    receptor = path.parent / yaml.safe_load(path.read_text())["target"]["receptor_pdbqt"]
    if sha256(receptor) != entry["receptor_sha256"]:
        raise ValueError("Receptor changed")
    coords, _ = receptor_atoms(receptor)
    return estimate(key, entry["receptor_sha256"], coords)


def estimate(key, digest, coords):
    result = {
        "target": key,
        "receptor_sha256": digest,
        "predictions": {"centroid": [coords.mean(0).tolist()]},
        "errors": {},
    }
    for method in METHODS[1:]:
        try:
            result["predictions"][method] = [v.tolist() for v in cavity_candidates(coords, method)]
        except ValueError as exc:
            result["predictions"][method] = []
            result["errors"][method] = str(exc)
    return result


def measure(row, entry):
    file = Path(entry["source_reference"])
    if sha256(file) != entry["source_reference_sha256"]:
        raise ValueError("Reference checksum mismatch")
    mol = next(iter(Chem.SDMolSupplier(str(file), removeHs=True)))
    xyz = np.asarray(mol.GetConformer().GetPositions())
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid reference")
    middle = (xyz.max(0) + xyz.min(0)) / 2
    results = {}
    for name, guesses in row["predictions"].items():
        distances = [float(np.linalg.norm(middle - p)) for p in guesses]
        results[name] = dict(
            distance=distances[0] if distances else None,
            within4=bool(distances and distances[0] <= 4),
            full_box=bool(guesses and np.all(np.abs(xyz - guesses[0]) <= 10)),
            any3=bool(distances and min(distances) <= 4),
        )
    return dict(
        target=row["target"], reference_sha256=entry["source_reference_sha256"], scores=results
    )


def summarize(rows):
    metrics = {}
    for name in METHODS:
        scores = [r["scores"][name] for r in rows]
        errors = [s["distance"] for s in scores if s["distance"] is not None]
        metrics[name] = dict(
            n=len(scores),
            failures=len(scores) - len(errors),
            median=float(np.median(errors)) if errors else None,
            **{field: sum(s[field] for s in scores) for field in ("within4", "full_box", "any3")},
        )
    pairs = np.asarray(
        [
            [r["scores"][m]["distance"] for m in METHODS[1:]]
            for r in rows
            if all(r["scores"][m]["distance"] is not None for m in METHODS[1:])
        ]
    )
    old, new = metrics["peak6"], metrics["density9"]
    accept = (
        len(pairs) == len(rows)
        and new["median"] < old["median"]
        and all(new[k] >= old[k] for k in ("within4", "full_box"))
    )
    if len(pairs):
        ids = np.random.default_rng(DRAW_SEED).integers(len(pairs), size=(10000, len(pairs)))
        medians = np.median(pairs[ids], axis=1)
        metrics["paired"] = {
            "n": len(pairs),
            "closer": int(sum(pairs[:, 1] < pairs[:, 0])),
            "median_reduction": float(np.median(pairs[:, 0]) - np.median(pairs[:, 1])),
            "interval95": np.quantile(medians[:, 0] - medians[:, 1], [0.025, 0.975]).tolist(),
        }
    return {"metrics": metrics, "meets_rule": accept}


def run(root: Path, group: str, output: Path, plan_file: Path):
    available = {k: e for k, (name, e) in catalog(root).items() if name == "molgenbench"}
    plan = json.loads(plan_file.read_text())
    partitions = split(available)
    if len(available) != 34 or any(partitions[g] != plan[g] for g in partitions):
        raise ValueError("This data release does not match the frozen target split")
    if len({v["receptor_sha256"] for v in available.values()}) != len(available):
        raise ValueError("Duplicate receptors in the protocol")
    keys = partitions[group]
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "protocol.json",
        dict(
            started=utc_now(),
            keys=keys,
            plan_sha256=sha256(plan_file),
            code=sha256(Path(__file__)),
            estimator=sha256(Path(target_input.__file__)),
            split=group,
        ),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        predictions = list(pool.map(predict, [(k, available[k]) for k in keys]))
    write_json(output / "predictions.json", predictions)
    rows = [measure(row, available[row["target"]]) for row in predictions]
    write_json(output / "errors.json", rows)
    result = summarize(rows)
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("dev", "hold"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.data_root, args.group, args.output, args.plan), indent=2))
