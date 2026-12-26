"""Secondary geometry-only diagnostic on the other MolGenBench structures.

No receptor repairs or docking. Keep a failure row for every rejected input.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from audit_pockets import METHODS, estimate, measure, summarize

from ligand_opt.benchmark_download import DATA_ROOT
from ligand_opt.target_input import _protein
from ligand_opt.utils import sha256, utc_now, write_json


def raw_prediction(folder):
    key = folder.name
    path = folder / f"{key}_prep.pdb"
    try:
        _, rows, _, _ = _protein(path.read_bytes())
        coords = np.array([[float(line[i : i + 8]) for i in (30, 38, 46)] for line in rows])
        return estimate(key, sha256(path), coords)
    except (ValueError, OSError) as exc:
        return dict(target=key, predictions={m: [] for m in METHODS}, errors={"input": str(exc)})


def stress(root, output):
    folder = root / "datasets/molgenbench"
    catalog = json.loads(
        (folder / "prepared/full_release_parallel_smoke/manifest.json").read_text()
    )
    data = folder / "extracted/MolGenBench_Version4"
    keys = sorted(catalog["unfulfilled_targets"])
    if len(set(keys)) != 86 or set(keys) & {t["target"] for t in catalog["tasks"]}:
        raise ValueError("Unexpected target split")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "protocol.json",
        dict(
            started=utc_now(),
            targets=keys,
            selection="All 86 unprepared targets. Same methods. First series by sorted ID. Single chain with resolved alternate locations. Failures count as misses. No deployment decision.",
        ),
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        predictions = list(pool.map(raw_prediction, [data / k for k in keys]))
    write_json(output / "predictions.json", predictions)
    rows = []
    for row in predictions:
        key = row["target"]
        base = data / key / "reference_active_molecules/Hit2Lead"
        with (base / "top5_common_scaffold_info.csv").open() as stream:
            record = min(csv.DictReader(stream), key=lambda item: item["SeriseID"])
        if record["UniProt_ID"] != key:
            raise ValueError("Reference identity mismatch")
        pose = base / f"{key}_{record['SeriseID']}_reference_ligand_pose_with_h.sdf"
        rows.append(measure(row, dict(source_reference=pose, source_reference_sha256=sha256(pose))))
    write_json(output / "errors.json", rows)
    result = summarize(rows)["metrics"]
    write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stress(args.data_root, args.output), indent=2))
