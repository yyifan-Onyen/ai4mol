"""Read-only recount of a completed CRBN/LWK/YY1 run. No inference, docking or API calls."""

import argparse
import csv
import json
from pathlib import Path

import gemmi
import numpy as np
from meeko import PDBQTMolecule, RDKitMolCreate
from rdkit import Chem
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.glue import CONTROLS
from ligand_opt.glue_geometry import (
    ANCHOR,
    RADII,
    geometry_metrics,
    heavy_map,
    pocket_transform,
    points,
    pose_metrics,
    radii,
    read_pose,
    rmsd,
    xyz,
)
from ligand_opt.glue_inputs import sequence
from ligand_opt.glue_openfold import atom_labels
from ligand_opt.glue_run import PROTOCOL, SEEDS, aggregate, checked_panel, select, verified_inputs
from ligand_opt.glue_validation import BINARY_SEEDS, HOLDOUT, interpret
from ligand_opt.molecular_audit import audit_search, verified_pose
from ligand_opt.utils import sha256, source_sha256, write_json


def read(file):
    return json.loads(file.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_of3(folder, manifest, info, cid, rec):
    """Recount YY1 ZF2 contacts from every CIF, including the five ligand-free models."""
    directory = folder / "predictions" / manifest["names"][cid] / "seed_2026"
    files = sorted(directory.glob("*_model.cif"))
    require(len(files) == len(rec["samples"]) == 5, "OpenFold3 ensemble size")
    count = 0
    for path, sample in zip(files, rec["samples"], strict=True):
        require(path.name == sample["model"] and sha256(path) == sample["sha256"], path.name)
        model = gemmi.read_structure(str(path))[0]
        for chain in "AT":
            require(sequence(model[chain]) == info["sequences"][chain], "OpenFold3 identity")
        zf = xyz(points([r for r in model["T"] if 325 <= r.seqid.num <= 347]))
        d = cKDTree(xyz(points(model["A"]))).query(zf)[0].min()
        confidence = read(
            path.with_name(path.name.replace("_model.cif", "_confidences_aggregated.json"))
        )
        require(
            round(float(d), 4) == sample["zf2_to_CRBN_min_A"]
            and sample["iptm"] == confidence["iptm"],
            f"OpenFold3 confidence or ZF2 distance {cid}",
        )
        count += sample["zf2_to_CRBN_min_A"] <= 4
    require(count == rec["zf2_at_crbn"], "OpenFold3 ZF2 count")


def check_local(sample, original, info, sdf_path, base, ref, entry):
    """Read saved optimized heavy atoms, project YY1 and apply the original cutoffs."""
    # The SDF writer rounds the float32 coordinates returned by Meeko. Recover
    # the original numbers from the saved PDBQT before applying any cutoff.
    (raw,) = RDKitMolCreate.from_pdbqt_mol(
        PDBQTMolecule(sdf_path.with_suffix(".pdbqt").read_text(), skip_typing=True)
    )
    mol = Chem.RemoveHs(raw)
    (exported,) = Chem.SDMolSupplier(str(sdf_path))
    require(
        exported is not None
        and Chem.MolToSmiles(exported) == entry["smiles"] == Chem.MolToSmiles(mol)
        and np.allclose(
            exported.GetConformer().GetPositions(),
            mol.GetConformer().GetPositions(),
            atol=0.00005,
            rtol=0,
        ),
        "Local PDBQT/SDF identity or coordinate mismatch",
    )
    _, a, t, valid = read_pose(original, info, entry["smiles"])
    project = pocket_transform(a, ref, info["pocket_indices"])
    mapped, extra = heavy_map(base, mol, entry["site"])
    anchor = np.asarray(ANCHOR) - 1
    positions = mol.GetConformer().GetPositions()
    err = rmsd(positions[np.asarray(mapped)[anchor]], base.GetConformer().GetPositions()[anchor])
    dt = cdist(positions, project(xyz(t)))
    require(
        err == sample["anchor_rmsd_A"] and round(float(dt.min()), 4) == sample["closest_YY1_A"],
        "Local anchor or minimum distance mismatch",
    )
    if not extra:
        require(sample["retained"] is None, "Parent cannot have an added atom")
        return
    d = float(dt[extra].min())
    vdw = [RADII.GetRvdw(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in extra]
    overlap = float((np.array(vdw)[:, None] + radii(t) - dt[extra]).max())
    passed = bool(valid and err <= 2 and dt.min() >= 2 and overlap <= 0.6 and d <= 4)
    require(
        round(d, 4) == sample["added_YY1_A"]
        and round(overlap, 4) == sample["added_overlap_YY1_A"]
        and sample["retained"] is passed,
        "Local retained contact mismatch",
    )


def sdf(path, table, expected):
    ids = []
    for mol in Chem.SDMolSupplier(str(path)):
        require(mol is not None and mol.GetConformer().Is3D(), path.name)
        cid = mol.GetProp("candidate_id")
        require(
            Chem.MolToSmiles(mol) == mol.GetProp("SMILES") == table[cid]["smiles"]
            and mol.GetProp("InChIKey") == Chem.MolToInchiKey(mol),
            f"SDF mismatch {cid}",
        )
        ids.append(cid)
    require(ids == expected, f"SDF ordering {path.name}")


def check_pairs(run, panel, result, table):
    selected = result["binary_submitted"]
    values = []
    summary = sha256(panel / "summary.json")
    task = read(panel / "protocol.json")["task"]
    for seed in BINARY_SEEDS if selected != "c0000" else ():
        folder = run / "binary_check" / str(seed)
        trial = read(folder / "review.json")
        require(
            trial["summary_sha256"] == summary
            and trial["selected_candidate_id"] == selected
            and trial["status"] == "completed"
            and trial["seed"] == seed
            and trial["exhaustiveness"] == task["docking"]["exhaustiveness"]
            and set(trial["results"]) == {"c0000", selected},
            "Invalid paired Vina record",
        )
        for cid, rec in trial["results"].items():
            require(rec["smiles"] == table[cid]["smiles"], "Replaced Vina candidate")
            verified_pose(folder, cid, task, seed, rec)
        values.append(
            round(trial["results"]["c0000"]["score"] - trial["results"][selected]["score"], 3)
        )
    cutoff = task["min_improvement"]
    paired = dict(
        submitted=selected,
        improvements=values,
        threshold=cutoff,
        met=sum(v >= cutoff for v in values),
        seeds=list(BINARY_SEEDS) if values else [],
    )
    require(paired == read(run / "binary_check/scores.json"), "Paired score mismatch")
    return paired


def review_snapshot(run: Path, panel: Path, protocol: dict):
    """Never assume the proposal harness and later validation used identical code."""
    if "review_source" in protocol:
        require(protocol["review_source"] == "source_snapshot", "Unknown review source")
        folder = run / "source_snapshot"
        require(
            folder.is_dir()
            and not folder.is_symlink()
            and (folder / "glue_run.py").is_file()
            and source_sha256(folder) == protocol["source"],
            "Changed review source",
        )
        return folder
    # Older local panels also carry the review code if the two source hashes match.
    folder = panel / "source_snapshot"
    if (folder / "glue_run.py").is_file() and source_sha256(folder) == protocol["source"]:
        return folder
    return None


def check(run: Path, root: Path):
    data = root / "datasets/crbn_yy1"
    info = verified_inputs(data)
    protocol = read(run / "protocol.json")
    require(
        info == read(run / "inputs.json")
        and sha256(run / "inputs.json") == protocol["input_hash"]
        and all(protocol[k] == v for k, v in json.loads(json.dumps(PROTOCOL)).items()),
        "Input or protocol mismatch",
    )
    result = read(run / "results.json")
    require(result["status"] == "completed" and result["experiment"] is False, "Incomplete run")
    for name, digest in result["artifacts"].items():
        require(Path(name).name == name and sha256(run / name) == digest, name)
    source = read(run / "panel_source.json")
    panel = Path(source["path"])
    review_code = review_snapshot(run, panel, protocol)
    for name, digest in source["sha256"].items():
        require(Path(name).name == name and sha256(panel / name) == digest, name)
    menu = read(run / "prescreen.json")
    summary, proposals = checked_panel(panel, menu, info)
    audit = audit_search(panel)
    table = {r["candidate_id"]: r for r in result["candidates"]}
    require(
        list(table) == list(proposals)
        and result["binary_submitted"] == audit["submitted"]
        and result["binary_score"] == summary["best_score"]
        and result["structures"] == len(table) * 6,
        "Wrong panel",
    )
    of = read(run / "openfold3/results.json")
    manifest = read(run / "openfold3/protocol.json")
    require(
        manifest["seed"] == 2026
        and manifest["samples"] == 5
        and not manifest["templates"]
        and set(of) == {*table, "apo"},
        "Incomplete OpenFold3 control",
    )
    folder = Path(manifest["folder"])
    for name, digest in manifest["files"].items():
        require(sha256(folder / name) == digest, "Changed OpenFold3 file")
    local = read(run / "local_check/results.json")
    base = next(iter(Chem.SDMolSupplier(str(data / "prepared/lwk.sdf"))))
    ref = gemmi.read_structure(str(data / "prepared/crbn.cif"))[0]["A"]
    local_protocol = read(run / "local_check/protocol.json")
    require(
        local_protocol["receptor"] == info["sha256"]["prepared_A.pdbqt"]
        and local_protocol["seed"] == 2026
        and local_protocol["max_anchor_A"] == local_protocol["min_distance_A"] == 2
        and local_protocol["max_contact_A"] == 4
        and local_protocol["max_overlap_A"] == 0.6,
        "Local protocol mismatch",
    )
    for cid, rec in of.items():
        check_of3(folder, manifest, info, cid, rec)
    rows, representatives = [], []
    for cid, entry in table.items():
        row = read(run / "metrics" / f"{cid}.json")
        site, smi = entry["site"], entry["smiles"]
        require(
            row["smiles"] == proposals[cid]["smiles"] == smi == of[cid]["smiles"]
            and row["name"] == proposals[cid]["name"] == entry["name"]
            and site == proposals[cid]["site"]
            and entry["binary_vina"] == read(panel / "candidates" / cid / "docking.json")["score"],
            f"Wrong molecule {cid}",
        )
        extra = read(run / "holdout" / f"{cid}.json")
        require(extra["seed"] == HOLDOUT and extra["smiles"] == smi, "Wrong holdout")
        by_seed = {}
        for seed in (*SEEDS, HOLDOUT):
            path = Path(extra["path"] if seed == HOLDOUT else row["paths"][str(seed)])
            recorded = extra["samples"] if seed == HOLDOUT else row["samples"][str(seed)]
            require(len(recorded) == 3, "Incomplete Boltz-2 ensemble")
            by_seed[seed] = [
                pose_metrics(f, data, info, smi, site)
                for f in sorted(path.glob("complex_model_*.cif"))
            ]
            require(by_seed[seed] == recorded, f"Boltz-2 sample mismatch {cid} seed {seed}")
        checks = by_seed.pop(HOLDOUT)
        recounted = aggregate(cid, proposals[cid], by_seed)
        # JSON object keys are strings even when the original residue numbers are integers.
        recounted["added_YY1_residue_counts"] = {
            str(k): v for k, v in recounted["added_YY1_residue_counts"].items()
        }
        require(
            all(row[k] == v for k, v in recounted.items()) and entry["passed"] == row["passed"],
            f"Failed primary recount {cid}",
        )
        rows.append({**recounted, "samples": by_seed})
        if site:
            for threshold, counts in recounted["contacts"].items():
                require(
                    counts == [entry[f"valid_{threshold}A_seed_{seed}"] for seed in SEEDS],
                    f"Wrong contact count at {threshold}",
                )
        if entry["valid_poses"]:
            representatives.append(cid)
            sdf(run / f"{cid}.sdf", table, [cid])
            first = next((s, t["model"]) for s in SEEDS for t in by_seed[s] if t["geometry_ok"])
            require(
                first == (entry["representative_seed"], entry["representative_model"])
                and sha256(run / f"{cid}.cif")
                == sha256(Path(row["paths"][str(first[0])]) / first[1]),
                "Wrong representative",
            )
        models = of[cid]["samples"]
        require(len(models) == 5 and len(local[cid]) == 6, "Incomplete auxiliary ensemble")
        for m in models:
            file = folder / "predictions" / manifest["names"][cid] / "seed_2026" / m["model"]
            stats = geometry_metrics(file, data, info, smi, site, naming=atom_labels)
            require(all(m[k] == v for k, v in stats.items()), f"OpenFold3 sample mismatch {cid}")
        expected = {(s, v["model"]) for s in SEEDS for v in by_seed[s]}
        require(expected == {(s["seed"], s["model"]) for s in local[cid]}, "Wrong local ensemble")
        for sample in local[cid]:
            seed, model = str(sample["seed"]), sample["model"]
            require(
                sha256(Path(row["paths"][seed]) / model) == sample["sha256"],
                "Local check input mismatch",
            )
            f = run / "local_check" / cid / seed / Path(model).stem / "local.sdf"
            check_local(sample, Path(row["paths"][seed]) / model, info, f, base, ref, entry)
        if site:
            for key, group in (("holdout", checks), ("openfold3", models)):
                n = sum(s["geometry_ok"] and s["added_within_A"]["4.0"] for s in group)
                require(n == entry[key], f"Wrong {key} recount {cid}")
            require(
                sum(s["retained"] for s in local[cid]) == entry["local"], "Local count mismatch"
            )
    sdf(run / "candidates.sdf", table, representatives)
    passed = [r["candidate_id"] for r in select(rows)]
    if passed:
        sdf(run / "shortlist.sdf", table, passed)
    require(
        result["passed"] == passed
        and result["ternary_selected"] == (passed or [None])[0]
        and all(table[cid]["rank"] == i for i, cid in enumerate(passed, 1)),
        "Primary ranking",
    )
    pairs = check_pairs(run, panel, result, table)
    apo = of["apo"]["samples"]
    require(len(apo) == 5, "Incomplete apo ensemble")
    review = interpret(result, pairs, sum(r["zf2_to_CRBN_min_A"] <= 4 for r in apo))
    require(result["review"] == review == read(run / "review.json"), "Review mismatch")
    primary = read(run / "primary.json")["candidates"]
    with (run / "candidates.csv").open() as f:
        for row, rec in zip(primary, csv.DictReader(f), strict=True):
            require(set(row) == set(rec), "Primary CSV columns")
            entry = table[row["candidate_id"]]
            for k, v in row.items():
                text = json.dumps(v) if isinstance(v, (dict, list)) else "" if v is None else str(v)
                require(v == entry[k] and rec[k] == text, f"Primary CSV mismatch {k}")
    require(len(primary) == len(table), "Primary CSV length")
    with (run / "comparison.csv").open() as f:
        records = list(csv.DictReader(f))
        require(
            len(records) == len(table) and {r["candidate_id"] for r in records} == set(table),
            "Comparison CSV IDs",
        )
        for rec in records:
            cid = rec["candidate_id"]
            priority = review["priority"]
            rank = priority.index(cid) + 1 if cid in priority else None
            values = {**table[cid], "review_rank": rank}
            require(
                all(v == ("" if values[k] is None else str(values[k])) for k, v in rec.items()),
                "CSV value mismatch",
            )
    return dict(
        panel=audit,
        structures=result["structures"],
        holdout=len(table) * 3,
        openfold3=len(of) * 5,
        local=len(table) * 6,
        paired=pairs,
        primary=passed,
        recommended=review["recommended"],
        review_source_verified=review_code is not None,
        missing_controls=sorted(set(CONTROLS) - {r["name"] for r in table.values()}),
        results_sha256=sha256(run / "results.json"),
    )


def compare_controls(run, reference, output, root):
    """Fill a separate comparison table only. Never add historical rows to the model ranking."""
    results = [check(folder, root) for folder in (run, reference)]
    for name in ("prescreen.json", "inputs.json"):
        require(sha256(run / name) == sha256(reference / name), "Control input mismatch")
    snapshots = [
        review_snapshot(
            folder,
            Path(read(folder / "panel_source.json")["path"]),
            read(folder / "protocol.json"),
        )
        for folder in (run, reference)
    ]
    require(all(snapshots), "No matching review source for cross-run comparison")
    for name in (
        "glue_geometry.py",
        "glue_validation.py",
        "glue_openfold.py",
        "glue_local.py",
        "glue_predict.py",
        "docking.py",
    ):
        require(sha256(snapshots[0] / name) == sha256(snapshots[1] / name), "Different evaluation code")
    tables = [
        {c["name"]: c for c in read(folder / "results.json")["candidates"]}
        for folder in (run, reference)
    ]
    columns = [
        "name",
        "smiles",
        "binary_vina",
        "valid_4.0A_seed_17",
        "valid_4.0A_seed_101",
        "passed",
        "holdout",
        "openfold3",
        "local",
    ]
    common = sorted(tables[0].keys() & tables[1].keys())
    for name in common:
        require(
            all(tables[0][name][k] == tables[1][name][k] for k in columns),
            f"Discordant common control {name}",
        )
    output.mkdir(parents=True, exist_ok=False)
    with (
        (output / "controls.csv").open("w", newline="") as stream,
        Chem.SDWriter(str(output / "controls.sdf")) as writer,
    ):
        csv_out = csv.DictWriter(stream, fieldnames=["source", "method", "original_id", *columns])
        csv_out.writeheader()
        for name in CONTROLS:
            idx = 0 if name in tables[0] else 1
            directory = [run, reference][idx]
            entry = tables[idx][name]
            cid = entry["candidate_id"]
            rec = dict(
                source=directory.name,
                method=results[idx]["panel"]["method"],
                original_id=cid,
                **{k: entry[k] for k in columns},
            )
            csv_out.writerow(rec)
            mol = next(iter(Chem.SDMolSupplier(str(directory / f"{cid}.sdf"))))
            mol.SetProp("_Name", name)
            mol.SetProp("source_run", directory.name)
            mol.SetProp("method", rec["method"])
            writer.write(mol)
    write_json(
        output / "comparison_audit.json",
        dict(
            primary=results[0],
            reference=results[1],
            matching_common_molecules=common,
            note="Separate controls only. Rankings unchanged.",
        ),
    )
    return results[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--controls-from", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.controls_from) != bool(args.output):
        parser.error("Use --controls-from and --output together")
    outcome = (
        compare_controls(args.run, args.controls_from, args.output, args.data_root)
        if args.controls_from
        else check(args.run, args.data_root)
    )
    print(json.dumps(outcome, indent=2))
