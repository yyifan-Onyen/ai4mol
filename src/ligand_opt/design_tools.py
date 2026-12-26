"""Bind local, identity-checked archives and review an already locked Studio selection."""

from __future__ import annotations

import json
from pathlib import Path

from .evidence import ASSAY_TOOL
from .mcp_tools import TOOL_NAMES
from .target_references import (
    REFERENCE_TOOLS,
    bind_reference,
    identity,
    load_references,
    reference_index,
)
from .utils import sha256, write_json


def _tutorial_snapshot(task, directory: Path, output: Path) -> None:
    """The original 1IEP snapshot predates the addition of P00520 to the demo task."""
    target = identity(task)
    if target["pdb_id"] != "1IEP" or target["uniprot_id"] != "P00520":
        return
    path = directory / "1iep-with-confidence.json"
    if not path.is_file():
        return
    snapshot = json.loads(path.read_text())
    if snapshot.get("target") != {**target, "uniprot_id": None}:
        return
    sources = snapshot["sources"]
    pdb = sources["pdb"]
    protein = sources["uniprot"]
    if pdb["status"] != "ok" or protein["status"] != "ok":
        return
    accessions = {u for p in pdb["data"]["proteins"] for u in p["uniprot_ids"]}
    if (
        pdb["data"]["entry_id"] != target["pdb_id"]
        or accessions != {target["uniprot_id"]}
        or protein["data"]["accession"] != target["uniprot_id"]
    ):
        raise ValueError("Conflicting 1IEP/P00520 tutorial reference records")
    # Do not modify the shared snapshot or weaken the regular reference loader.
    derived = output / "tutorial_reference.json"
    write_json(derived, {**snapshot, "target": target, "original_sha256": sha256(path)})
    task.target.references = derived
    load_references(task)


def bind_design_evidence(task, root, output, *, prepared, references=None, assays=None):
    """Only prepared IDs can auto-bind. Explicit files are CLI-only, never browser paths."""
    if task.codex.evidence_mode == "off":
        if references or assays:
            raise ValueError("Evidence is off. Remove the explicit evidence files.")
        return
    if references:
        task.target.references = references.resolve()
        load_references(task)
    if assays:
        task.target.assays = assays.resolve()
    if not prepared:
        return
    refs = root / "datasets/target-references/prepared"
    if task.target.references is None and refs.is_dir():
        bind_reference(task, reference_index(refs))
        if task.target.references is None:
            _tutorial_snapshot(task, refs, output)

    accession = task.target.uniprot_id
    if not accession or task.target.assays is not None:
        return
    matches = []
    for split in (root / "datasets/chembl/prepared").glob("*/split.csv"):
        provenance = split.with_name("provenance.json")
        if not provenance.is_file():
            continue
        meta = json.loads(provenance.read_text())
        if meta.get("uniprot") != accession or not meta.get("target_id"):
            continue
        if task.target.assay_target_id not in (None, meta["target_id"]):
            continue
        matches.append(split)
    if len(matches) > 1:
        raise ValueError("Multiple matching assay datasets. Select one with --assays.")
    if matches:
        task.target.assays = matches[0]


def review_locked_selection(session, chosen: str) -> dict:
    """Use read-only tools after selection. Diagnostics never feed back into ranking."""
    candidate = session.candidate(chosen)
    cid = {"candidate_id": chosen}
    start = session.tool_calls
    reads = {}
    for name in session.evidence.tools:
        reads[name] = session.tool(name, {})["evidence_id"]
    if session.evidence.assays:
        reads[ASSAY_TOOL] = session.tool(ASSAY_TOOL, cid)["evidence_id"]

    offset = next(i for i, row in enumerate(session.records) if row["candidate_id"] == chosen)
    history = session.tool("get_history", {"offset": offset, "limit": 1})
    if history["candidates"][0]["candidate_id"] != chosen:
        raise ValueError("Selected candidate differs from the recorded history")
    details = {"candidate_id": chosen, "evidence_ids": reads, "records": history["total"]}
    if session.task.codex.failure_credit:
        details["failure_events"] = session.tool("review_failures", {})["event_count"]
    # Geometry is optional. Keep failed reads in the ledger, never infer missing results.
    skipped, failed = [], []
    pose = candidate.get("pose_sdf")
    checks = {
        "inspect_contact_evidence": all(
            "distance_contacts" in (row.get("contacts") or {})
            for row in (session.initial, candidate)
        ),
        "inspect_pose_agreement": pose and Path(pose).with_name("poses.sdf").is_file(),
    }
    for name, ready in checks.items():
        if not ready:
            skipped.append(name)
            continue
        before = session.tool_calls
        try:
            result = session.tool(name, cid)
        except (ValueError, OSError, RuntimeError):
            if session.tool_calls == before:
                raise  # A budget violation is not a failed geometry read.
            failed.append(name)
            continue
        if name == "inspect_contact_evidence":
            details["shared_contacts"] = len(result["shared_residues"])
        else:
            details["pose_count"] = result["pose_count"]
    details.update(skipped=skipped, failed=failed)
    details["calls"] = session.tool_calls - start
    session.decision("selection_review", **details)
    return details


def tool_coverage(session, report: dict) -> dict:
    """No raw evidence, filenames, structures or assay measurements in the UI summary."""
    available = set(report["available"])
    used = {c["tool"] for c in report["calls"]}
    successful = {c["tool"] for c in report["calls"] if not c["error"]}
    missing = {}
    for name in TOOL_NAMES:
        if name in available:
            continue
        if name in REFERENCE_TOOLS:
            record = session.references.get("sources", {}).get(REFERENCE_TOOLS[name], {})
            reason = record.get("status", "missing_reference")
        elif name == ASSAY_TOOL:
            reason = "missing_train_assays"
        else:
            reason = "disabled"
        if session.evidence.mode == "off" and (name in REFERENCE_TOOLS or name == ASSAY_TOOL):
            reason = "disabled"
        missing[name] = reason
    return {
        "registered": len(TOOL_NAMES),
        "enabled": len(available),
        "called": len(used),
        "successful": len(successful),
        "unavailable": missing,
        "unused": sorted(available - used),
        "failed_only": sorted(used - successful),
    }
