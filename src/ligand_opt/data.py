from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import requests
import yaml
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

from .chemistry import canonical
from .models import Constraints, Ligand, Pocket, Target, Task, load_task
from .utils import sha256, utc_now, write_json

DEMO_COMMIT = "bb64e5e26b520569a86360d69248069b5e665b3f"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
ASSAY_FIELDS = [
    "target_id",
    "assay_id",
    "compound_id",
    "smiles",
    "endpoint",
    "value",
    "unit",
    "relation",
    "split",
]


def make_task(
    target: str,
    receptor: Path,
    reference: Path,
    center: list[float],
    size: list[float],
    output: Path,
    task_id: str,
    uniprot_id: str | None = None,
    pdb_id: str | None = None,
    assay_target_id: str | None = None,
) -> Task:
    mol = next(iter(Chem.SDMolSupplier(str(reference), removeHs=True)), None)
    if mol is None:
        raise ValueError("Reference SDF must contain a valid ligand")
    smiles = canonical(Chem.MolToSmiles(mol))
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    if not scaffold:
        raise ValueError("No ring scaffold found; specify a scaffold manually in the task manifest")
    task = Task(
        task_id=task_id,
        target=Target(
            name=target,
            receptor_pdbqt=receptor.resolve(),
            pocket=Pocket(center=tuple(center), size=tuple(size)),
            uniprot_id=uniprot_id,
            pdb_id=pdb_id,
            assay_target_id=assay_target_id,
        ),
        initial_ligand=Ligand(smiles=smiles, reference_sdf=reference.resolve()),
        constraints=Constraints(scaffold_smiles=scaffold),
    )
    if output.exists():
        raise ValueError(f"Refusing to overwrite task: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
    return task


def fetch_demo(output: Path) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = f"https://raw.githubusercontent.com/forlilab/AutoDock-Vina/{DEMO_COMMIT}/example/basic_docking"
    files = {
        "1iep_receptor.pdbqt": "solution/1iep_receptor.pdbqt",
        "1iep_ligand.sdf": "data/1iep_ligand.sdf",
        "1iep_receptorH.pdb": "data/1iep_receptorH.pdb",
    }
    sources = []
    for name, relative in files.items():
        url = f"{root}/{relative}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path = output / name
        if path.exists() and path.read_bytes() != response.content:
            raise ValueError(f"Existing demo file differs from pinned source: {path}")
        path.write_bytes(response.content)
        sources.append({"file": name, "url": url, "sha256": sha256(path)})
    task_path = output / "task.yaml"
    if not task_path.exists():
        task = make_task(
            "ABL1 tutorial (1IEP)",
            output / "1iep_receptor.pdbqt",
            output / "1iep_ligand.sdf",
            [15.190, 53.903, 16.917],
            [20, 20, 20],
            task_path,
            "abl1_1iep_demo",
        )
        task.target.pdb_id = "1IEP"
        task.provenance = "AutoDock Vina official tutorial; engineering demo, not a benchmark"
        task.budget.max_steps = 3
        task.budget.max_docking_evaluations = 7
        task_path.write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
        smoke = task.model_copy(deep=True)
        smoke.task_id = "abl1_1iep_smoke"
        smoke.budget.max_steps = 1
        smoke.budget.max_docking_evaluations = 2
        smoke.budget.candidates_per_step = 1
        smoke.budget.max_proposals = 40
        smoke.docking.exhaustiveness = 2
        (output / "smoke.yaml").write_text(
            yaml.safe_dump(smoke.model_dump(mode="json"), sort_keys=False)
        )
    codex_smoke_path = output / "codex_smoke.yaml"
    if not codex_smoke_path.exists():
        codex_smoke = load_task(task_path)
        codex_smoke.task_id = "abl1_1iep_codex_smoke"
        codex_smoke.budget.max_steps = 3
        codex_smoke.budget.max_docking_evaluations = 2
        codex_smoke.budget.candidates_per_step = 1
        codex_smoke.budget.max_proposals = 6
        codex_smoke.codex.max_tool_calls = 20
        codex_smoke.docking.exhaustiveness = 2
        codex_smoke_path.write_text(
            yaml.safe_dump(codex_smoke.model_dump(mode="json"), sort_keys=False)
        )
    write_json(
        output / "provenance.json",
        {
            "retrieved_at": utc_now(),
            "repository_commit": DEMO_COMMIT,
            "sources": sources,
            "experimental_affinity_labels": None,
            "purpose": "Engineering demonstration; not evidence of biological optimization",
            "reference": "https://autodock-vina.readthedocs.io/en/latest/docking_basic.html",
        },
    )
    return task_path


def fetch_chembl(uniprot: str, endpoint: str, limit: int, output: Path) -> dict:
    if endpoint not in {"IC50", "Ki", "Kd"} or not 1 <= limit <= 10000:
        raise ValueError("Use IC50/Ki/Kd and a limit between 1 and 10000")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Data output directory must be empty")
    response = requests.get(
        f"{CHEMBL_API}/target.json",
        params={"target_components__accession": uniprot, "limit": 100},
        timeout=60,
    )
    response.raise_for_status()
    targets = [
        item
        for item in response.json()["targets"]
        if item["target_type"] == "SINGLE PROTEIN"
        and any(component["accession"] == uniprot for component in item["target_components"])
    ]
    if len(targets) != 1:
        raise ValueError(f"Expected one single-protein target, found {len(targets)}")
    target = targets[0]
    activities, pages = [], []
    while len(activities) < limit:
        response = requests.get(
            f"{CHEMBL_API}/activity.json",
            params={
                "target_chembl_id": target["target_chembl_id"],
                "standard_type": endpoint,
                "assay_type": "B",
                "limit": min(1000, limit - len(activities)),
                "offset": len(activities),
            },
            timeout=90,
        )
        response.raise_for_status()
        page = response.json()
        pages.append(page)
        batch = page["activities"]
        activities.extend(batch)
        if not batch or not page["page_meta"].get("next"):
            break
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "raw.json", {"target": target, "pages": pages})
    rows = []
    for item in activities:
        rows.append(
            {
                "target_id": target["target_chembl_id"],
                "assay_id": item.get("assay_chembl_id"),
                "compound_id": item.get("molecule_chembl_id"),
                "smiles": item.get("canonical_smiles"),
                "endpoint": item.get("standard_type"),
                "value": item.get("standard_value"),
                "unit": item.get("standard_units"),
                "relation": item.get("standard_relation"),
                "split": "unassigned",
            }
        )
    write_csv(output / "assays.csv", rows, ASSAY_FIELDS)
    result = {
        "target_id": target["target_chembl_id"],
        "target_name": target["pref_name"],
        "uniprot": uniprot,
        "endpoint": endpoint,
        "records": len(rows),
        "retrieved_at": utc_now(),
        "source": CHEMBL_API,
        "note": "Uncurated development data; no train/test assignment or benchmark claim",
    }
    write_json(output / "provenance.json", result)
    return result


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def curate_assays(source: Path, output: Path) -> dict:
    rows = read_csv(source)
    if not rows:
        raise ValueError("Assay CSV is empty")
    missing = set(ASSAY_FIELDS) - rows[0].keys()
    if missing:
        raise ValueError(f"Missing assay columns: {sorted(missing)}")
    factors = {"M": 1e9, "mM": 1e6, "uM": 1e3, "µM": 1e3, "μM": 1e3, "nM": 1, "pM": 1e-3}
    groups, rejected, memberships = defaultdict(list), [], defaultdict(set)
    identities = {}
    for number, original in enumerate(rows, start=2):
        row = {key: (value or "").strip() for key, value in original.items()}
        try:
            if any(not row[key] for key in ("target_id", "assay_id", "compound_id")):
                raise ValueError("Missing target, assay, or compound identity")
            if row["endpoint"] not in {"Kd", "Ki", "IC50"}:
                raise ValueError("Unsupported endpoint")
            if row["relation"] != "=":
                raise ValueError("Non-exact/censored measurement retained only in raw data")
            if row["unit"] not in factors:
                raise ValueError("Unsupported concentration unit")
            value = float(row["value"]) * factors[row["unit"]]
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Measurement must be positive and finite")
            row["smiles"] = canonical(row["smiles"])
            row["split"] = row["split"] or "unassigned"
            if row["split"] not in {"train", "validation", "test", "unassigned"}:
                raise ValueError("Invalid split")
            identity = (row["target_id"], row["compound_id"])
            if identity in identities and identities[identity] != row["smiles"]:
                raise ValueError("Compound identifier has conflicting molecular identities")
            identities[identity] = row["smiles"]
            memberships[(row["target_id"], row["smiles"])].add(row["split"])
            key = tuple(
                row[k] for k in ("target_id", "assay_id", "compound_id", "endpoint", "split")
            )
            groups[key].append((row, value))
        except (ValueError, TypeError) as exc:
            rejected.append({"line": number, "reason": str(exc), **original})
    for identity, splits in memberships.items():
        if len(splits - {"unassigned"}) > 1:
            raise ValueError(f"Same target/ligand appears across splits: {identity[0]}")
    clean = []
    for values in groups.values():
        row = values[0][0]
        measurements = [v for _, v in values]
        median = statistics.median(measurements)
        clean.append(
            {
                **{
                    k: row[k]
                    for k in ("target_id", "assay_id", "compound_id", "smiles", "endpoint", "split")
                },
                "value_nm": median,
                "p_activity": 9 - math.log10(median),
                "replicate_count": len(values),
                "min_nm": min(measurements),
                "max_nm": max(measurements),
            }
        )
    fields = [
        "target_id",
        "assay_id",
        "compound_id",
        "smiles",
        "endpoint",
        "split",
        "value_nm",
        "p_activity",
        "replicate_count",
        "min_nm",
        "max_nm",
    ]
    write_csv(output, clean, fields)
    write_csv(output.with_suffix(".rejected.csv"), rejected, ["line", "reason", *ASSAY_FIELDS])
    report = {
        "input_rows": len(rows),
        "clean_rows": len(clean),
        "rejected_rows": len(rejected),
        "assay_endpoint_groups": len(
            {(r["target_id"], r["assay_id"], r["endpoint"]) for r in clean}
        ),
        "aggregation": "Median within the same target/assay/compound/endpoint/split only",
        "source_sha256": sha256(source),
    }
    write_json(output.with_suffix(".report.json"), report)
    return report


def evaluate_ranking(assays: Path, scores: Path, output: Path, split: str) -> dict:
    labels = read_csv(assays)
    keys = ("target_id", "assay_id", "compound_id", "endpoint")
    lookup = {}
    for row in read_csv(scores):
        key = tuple(row[k] for k in keys)
        if not row.get("docking_score"):
            continue
        score = float(row["docking_score"])
        if not math.isfinite(score) or key in lookup:
            raise ValueError(
                "Scores must be finite and unique for each target/assay/compound/endpoint"
            )
        lookup[key] = score
    groups, count = defaultdict(list), 0
    for row in labels:
        if row["split"] != split:
            continue
        count += 1
        key = tuple(row[k] for k in keys)
        if key in lookup:
            groups[(row["target_id"], row["assay_id"], row["endpoint"])].append(
                (float(row["p_activity"]), -lookup[key])
            )
    results = []
    for (target, assay, endpoint), pairs in groups.items():
        correlation = None
        if len(pairs) >= 3 and len({p[0] for p in pairs}) > 1 and len({p[1] for p in pairs}) > 1:
            correlation = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)
        concordance, total = 0.0, 0
        for i, (a, b) in enumerate(pairs):
            for c, d in pairs[i + 1 :]:
                if a == c:
                    continue
                total += 1
                concordance += 0.5 if b == d else float((a - c) * (b - d) > 0)
        results.append(
            {
                "target_id": target,
                "assay_id": assay,
                "endpoint": endpoint,
                "n": len(pairs),
                "spearman": correlation,
                "pairwise_accuracy": concordance / total if total else None,
            }
        )
    report = {
        "split": split,
        "label_rows": count,
        "matched_rows": sum(r["n"] for r in results),
        "coverage": sum(r["n"] for r in results) / count if count else 0,
        "groups": results,
        "interpretation": "Retrospective evaluator calibration; not validation of novel generated ligands",
    }
    write_json(output, report)
    return report


def split_assays(source: Path, output: Path, mode: str, seed: int) -> dict:
    rows = read_csv(source)
    if not rows:
        raise ValueError("No curated assay rows")
    if any(row["split"] != "unassigned" for row in rows):
        raise ValueError("Input already has assigned splits; preserve existing test boundaries")
    groups = defaultdict(list)
    for row in rows:
        if mode == "target":
            key = row["target_id"]
        elif mode == "scaffold":
            mol = Chem.MolFromSmiles(row["smiles"])
            key = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "[ACYCLIC]"
        else:
            raise ValueError("Split mode must be scaffold or target")
        groups[key].append(row)
    if len(groups) < 3:
        raise ValueError("Need at least three groups for disjoint train/validation/test splits")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_test = max(1, int(len(keys) * 0.2))
    n_validation = max(1, int(len(keys) * 0.1))
    for index, key in enumerate(keys):
        split = (
            "test"
            if index < n_test
            else ("validation" if index < n_test + n_validation else "train")
        )
        for row in groups[key]:
            row["split"] = split
    write_csv(output, rows, list(rows[0]))
    report = {
        "mode": mode,
        "seed": seed,
        "groups": len(groups),
        "counts": {
            split: sum(r["split"] == split for r in rows)
            for split in ("train", "validation", "test")
        },
        "note": "Approximately 70/10/20 by group count, not by molecule count",
        "source_sha256": sha256(source),
    }
    write_json(output.with_suffix(".split.json"), report)
    return report
