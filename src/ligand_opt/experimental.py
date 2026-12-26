"""Prospective, paired assay handoff for a submitted ligand and its original control."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import yaml

from .chemistry import assess, canonical
from .data import read_csv, write_csv
from .models import Task, load_task
from .utils import sha256, utc_now, write_json

FILES = ("protocol.json", "summary.json", "candidates.csv")
FIELDS = [
    "plan_sha256",
    "target",
    "assay_id",
    "endpoint",
    "candidate_id",
    "smiles",
    "pair",
    "sample_id",
    "value_nM",
    "qc",
]
ENDPOINTS = ("IC50", "Ki", "Kd", "EC50")


def _submitted(run):
    protocol, summary = (json.loads((run / name).read_text()) for name in FILES[:2])
    task = Task.model_validate(protocol["task"])
    cid = summary["selected_candidate_id"]
    if (
        summary["status"] != "completed"
        or summary["task_id"] != task.task_id
        or not isinstance(cid, str)
        or not re.fullmatch(r"c[0-9]+", cid)
        or cid == "c0000"
    ):
        raise ValueError("A completed run with a submitted new candidate is required")
    compounds = {
        "c0000": canonical(task.initial_ligand.smiles),
        cid: canonical(summary["best_smiles"]),
    }
    if len(set(compounds.values())) != 2:
        raise ValueError("Submitted structure matches baseline")
    rows = read_csv(run / "candidates.csv")
    for key, smiles in compounds.items():
        matches = [r for r in rows if r["candidate_id"] == key]
        if (
            len(matches) != 1
            or matches[0]["status"] != "ok"
            or matches[0]["feasible"] != "True"
            or (matches[0]["is_initial"] == "True") != (key == "c0000")
            or canonical(matches[0]["smiles"]) != smiles
        ):
            raise ValueError(f"Candidate record mismatch for {key}")
    if not assess(compounds[cid], compounds["c0000"], task.constraints)["feasible"]:
        raise ValueError("Submitted candidate violates original constraints")
    return protocol, task, compounds


def _plan(run, assay_id, endpoint, pairs, min_fold, simulated=False):
    if (
        not isinstance(assay_id, str)
        or not re.fullmatch(r"[\w][\w ./:-]{0,99}", assay_id)
        or type(pairs) is not int
        or type(min_fold) not in (int, float)
        or type(simulated) is not bool
    ):
        raise ValueError("Invalid assay ID or measurement settings")
    if endpoint not in ENDPOINTS or not 1 <= pairs <= 1000:
        raise ValueError("Specify an assay ID, supported endpoint and 1–1000 paired measurements")
    if not math.isfinite(min_fold) or min_fold <= 1:
        raise ValueError("Minimum fold improvement must be finite and greater than one")
    protocol, task, compounds = _submitted(run)
    accession = (protocol.get("evidence", {}).get("protein") or {}).get("accession")
    if task.target.uniprot_id and accession and task.target.uniprot_id != accession:
        raise ValueError("Conflicting target accessions")
    if "SIMULATED_FEEDBACK" in task.provenance and not simulated:
        raise ValueError("Simulated lineage requires a simulated plan")
    return dict(
        **({"simulated": True} if simulated else {}),
        format="ligopt-paired-1",
        run=str(run.resolve()),
        hashes={name: sha256(run / name) for name in FILES},
        target=task.target.uniprot_id or accession or task.target.pdb_id or task.target.name,
        task_id=task.task_id,
        compounds=compounds,
        assay_id=assay_id,
        endpoint=endpoint,
        pairs=pairs,
        # CLI parses integral thresholds as floats, while browser JSON uses integers.
        min_fold=int(min_fold) if int(min_fold) == min_fold else min_fold,
        rule="every paired baseline_nM / candidate_nM >= min_fold",
    )


def _rows(plan, digest):
    for pair in range(1, plan["pairs"] + 1):
        for cid, smiles in plan["compounds"].items():
            yield dict(
                plan_sha256=digest,
                target=plan["target"],
                assay_id=plan["assay_id"],
                endpoint=plan["endpoint"],
                candidate_id=cid,
                smiles=smiles,
                pair=str(pair),
                **({"time_s": str(plan["time_s"])} if "time_s" in plan else {}),
            )


def prepare(run: Path, output: Path, assay_id, endpoint, pairs, min_fold, *, simulated=False):
    if not (run / "protocol.json").exists() and (run / "run/protocol.json").exists():
        run = run / "run"
    plan = _plan(run, assay_id, endpoint, pairs, min_fold, simulated)
    return write_plan(output, plan, FIELDS)


def write_plan(output, plan, fields):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    digest = sha256(output / "plan.json")
    write_csv(output / "measurements.csv", list(_rows(plan, digest)), fields)
    return dict(
        status="awaiting_measurements",
        simulated=plan.get("simulated", False),
        plan_sha256=digest,
        directory=output,
        target=plan["target"],
        compounds=plan["compounds"],
    )


def _measurements(raw, plan, digest, fields=FIELDS):
    records = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if records.fieldnames != fields:
        raise ValueError("Use the original measurement template columns")
    expected = {(r["pair"], r["candidate_id"]): r for r in _rows(plan, digest)}
    samples = set()
    values = {}
    failed = []
    for row in records:
        key = row["pair"], row["candidate_id"]
        frozen = expected.pop(key, None)
        if (
            None in row
            or None in row.values()
            or not frozen
            or any(row[k] != v for k, v in frozen.items())
        ):
            raise ValueError("Duplicate or mismatched measurement identity")
        sample = row["sample_id"].strip()
        if not sample or sample in samples:
            raise ValueError("Each measurement needs a unique sample_id")
        samples.add(sample)
        if row["qc"] == "fail":
            failed.append(sample)
            continue
        if row["qc"] != "pass":
            raise ValueError("qc must be pass or fail")
        if "value_pct" in fields:
            number = row["value_pct"].strip()
            if not re.fullmatch(r"(?:[0-9]{1,3}(?:\.[0-9]{0,12})?|\.[0-9]{1,12})", number):
                raise ValueError("Expected a percentage from 0 to 100")
            values[key] = Fraction(number)
            if values[key] > 100:
                raise ValueError("Expected a percentage from 0 to 100")
            continue
        if not re.fullmatch(
            r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", row["value_nM"].strip()
        ):
            raise ValueError("Expected an exact concentration in nM")
        value = float(row["value_nM"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Expected a finite positive concentration in nM")
        # Compare measured decimal ratios exactly at the cutoff (e.g. 0.3 / 0.1).
        values[key] = Fraction(row["value_nM"].strip())
    if expected:
        raise ValueError("Missing planned measurements")
    return values, failed


def checked_report(raw, plan, digest, source, fields):
    values, failed = _measurements(raw, plan, digest, fields)
    simulated = plan.get("simulated", False)
    raw_hash = hashlib.sha256(raw).hexdigest()
    if not source.is_file() or not source.stat().st_size or sha256(source) == raw_hash:
        raise ValueError("Supply a separate nonempty source record")
    report = dict(
        status="inconclusive",
        plan_sha256=digest,
        plan=plan,
        simulated=simulated,
        measurements_sha256=raw_hash,
        source=str(source.resolve()),
        source_sha256=sha256(source),
        failed_samples=failed,
        evidence="Simulated input for software testing only."
        if simulated
        else "User-reported measurements. Source authenticity and comparability require human review.",
    )
    return report, values


def decision(directory: Path, raw: bytes, source: Path):
    """Recompute the decision from the same records when resuming a Studio job."""
    plan_file = directory / "plan.json"
    plan = json.loads(plan_file.read_text())
    digest = sha256(plan_file)
    run = Path(plan["run"])
    if plan["format"] == "ligopt-ternary-1":
        from .glue_feedback import decision as ternary_decision

        return ternary_decision(run, plan, digest, raw, source)
    simulated = plan.get("simulated", False)
    if plan != _plan(
        run, plan["assay_id"], plan["endpoint"], plan["pairs"], plan["min_fold"], simulated
    ):
        raise ValueError("Plan or originating run changed")
    report, values = checked_report(raw, plan, digest, source, FIELDS)
    failed = report["failed_samples"]
    protocol, task, compounds = _submitted(run)
    cid = next(key for key in compounds if key != "c0000")
    report.update(next_parent=None, paired_folds=[])
    if not failed:
        ratios = [
            values[str(i), "c0000"] / values[str(i), cid] for i in range(1, plan["pairs"] + 1)
        ]
        passed = min(ratios) >= Fraction(str(plan["min_fold"]))
        try:
            folds = [float(f) for f in ratios]
        except OverflowError as exc:
            raise ValueError("Invalid paired ratios") from exc
        if not all(math.isfinite(f) and f > 0 for f in folds):
            raise ValueError("Invalid paired ratios")
        parent = cid if passed else "c0000"
        report.update(
            status="threshold_met" if passed else "threshold_not_met",
            paired_folds=folds,
            next_parent=parent,
        )
        if sha256(task.target.receptor_pdbqt) != protocol["receptor_sha256"]:
            raise ValueError("Receptor changed since submission")
        if simulated:
            task.provenance += " | SIMULATED_FEEDBACK"
            task.task_id += "_simulated"
        task.task_id += "_followup_" + report["measurements_sha256"][:12]
        task.provenance += (
            f" | paired plan {digest}, results {report['measurements_sha256']}, parent {parent}"
        )
        if passed:
            task.initial_ligand.smiles = compounds[parent]
            task.initial_ligand.reference_sdf = None
    return report, task if not failed else None


def review(directory: Path, results: Path, source: Path, output: Path):
    raw = results.read_bytes()
    report, task = decision(directory, raw, source)
    report["reviewed_at"] = utc_now()
    output.mkdir(parents=True, exist_ok=False)
    (output / "measurements.csv").write_bytes(raw)
    if task is not None:
        path = output / "next_task.yaml"
        path.write_text(yaml.safe_dump(task.model_dump(mode="json"), sort_keys=False))
        load_task(path)
        report["next_task_sha256"] = sha256(path)
    write_json(output / "report.json", report)
    return report
