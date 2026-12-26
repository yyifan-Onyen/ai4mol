"""Run a matched CRBN–X–YY1 challenge with neither a template nor pocket hints."""

from __future__ import annotations

import argparse
import json
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.glue_geometry import pocket_transform, points, pose_metrics, rmsd, xyz
from ligand_opt.glue_inputs import sequence
from ligand_opt.glue_predict import SAMPLES, predict, spec
from ligand_opt.glue_run import verified_inputs
from ligand_opt.utils import sha256, write_json


def zf2_contact(path, info):
    model = gemmi.read_structure(str(path))[0]
    for chain in "AT":
        if sequence(model[chain]) != info["sequences"][chain]:
            raise ValueError("Inconsistent protein identity")
    zf = xyz(points([r for r in model["T"] if 325 <= r.seqid.num <= 347]))
    distances = cKDTree(xyz(points(model["A"]))).query(zf)[0]
    if not np.isfinite(distances).all():
        raise ValueError("Invalid interchain distances")
    return dict(
        zf2_closest_A=round(float(distances.min()), 4), zf2_contact=bool(distances.min() <= 4)
    )


def compare_positions(report, data, info):
    """Compare placement of YY1 after fitting only the CRBN pocket, without fitting YY1."""
    ref = gemmi.read_structure(str(data / "prepared/crbn.cif"))[0]["A"]
    positions = {}
    for name, condition in report.items():
        positions[name] = []
        for sample in condition["samples"]:
            if sha256(Path(sample["path"])) != sample["sha256"]:
                raise ValueError("Changed structural prediction")
            model = gemmi.read_structure(sample["path"])[0]
            project = pocket_transform(points(model["A"]), ref, info["pocket_indices"])
            ca = np.array([list(model["T"][n - 1]["CA"][0].pos) for n in range(325, 348)])
            if not np.isfinite(ca).all():
                raise ValueError("Invalid YY1 coordinates")
            positions[name].append(project(ca))
    pairs = []
    for a, b in combinations_with_replacement(positions, 2):
        samples = combinations(positions[a], 2) if a == b else product(positions[a], positions[b])
        values = [rmsd(i, j) for i, j in samples]
        pairs.append(
            dict(first=a, second=b, median_A=round(float(np.median(values)), 4), rmsd_A=values)
        )
    return dict(
        interpretation="Exploratory pairwise YY1 residues 325–347 C-alpha RMSD after CRBN pocket alignment. Samples share model and seed.",
        comparisons=pairs,
    )


def run(root, reference, output, seed):
    data = root / "datasets/crbn_yy1"
    info = verified_inputs(data)
    results = json.loads((reference / "results.json").read_text())
    if (
        results["status"] != "completed"
        or json.loads((reference / "inputs.json").read_text()) != info
    ):
        raise ValueError("Need a completed CRBN–YY1 screen with matching inputs")
    lead = results["review"]["recommended"]
    if not lead:
        raise ValueError("No ternary candidate to challenge")
    by_id = {r["candidate_id"]: r for r in results["candidates"]}
    controls = [by_id[lead], by_id["c0000"], dict(name="apo", smiles=None, site=None)]
    settings = dict(
        version=1,
        seed=seed,
        reference=sha256(reference / "results.json"),
        reference_id=lead,
        templates=False,
        pocket_constraints=False,
        models_per_condition=SAMPLES,
        conditions=[{k: r[k] for k in ("name", "smiles", "site")} for r in controls],
        interpretation="Exploratory cofolding consistency only. No binding or kinetic measurement.",
    )
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "settings.json"
    if lock.exists() and json.loads(lock.read_text()) != settings:
        raise ValueError("Incompatible existing challenge")
    write_json(lock, settings)
    report = {}
    for row in controls:
        name, smi, site = row["name"], row["smiles"], row["site"]
        print(f"Assessing {name} at seed {seed}", flush=True)
        folder = predict(
            data, smi, seed, root / "datasets/boltz/prepared", data / "prepared/blind", blind=True
        )
        request = json.loads((folder.parents[2] / "request.json").read_text())
        if request["input"] != spec(data, smi, blind=True) or set(request["input"]) != {
            "sequences",
            "version",
        }:
            raise ValueError("Unexpected structural prior")
        samples = []
        for path in sorted(folder.glob("complex_model_*.cif")):
            stats = zf2_contact(path, info)
            if smi:
                stats.update(pose_metrics(path, data, info, smi, site))
            else:
                if sorted(c.name for c in gemmi.read_structure(str(path))[0]) != ["A", "T"]:
                    raise ValueError("Unexpected chain in no-ligand control")
            samples.append(dict(path=str(path), sha256=sha256(path), **stats))
        if len(samples) != SAMPLES:
            raise ValueError("Incomplete challenge")
        counts = dict(zf2_contacts=sum(r["zf2_contact"] for r in samples))
        if smi:
            counts["valid_bridges"] = sum(r["geometry_ok"] and bool(r["yy1_4A"]) for r in samples)
        if site:
            counts["added_contacts"] = sum(
                r["geometry_ok"] and r["added_within_A"]["4.0"] for r in samples
            )
        print(name, counts, flush=True)
        report[name] = dict(samples=samples, **counts)
        write_json(output / "observations.json", report)
    write_json(output / "challenge.json", dict(protocol=settings, conditions=report))
    write_json(output / "positions.json", compare_positions(report, data, info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=613)
    args = parser.parse_args()
    run(args.data_root, args.reference, args.output, args.seed)
