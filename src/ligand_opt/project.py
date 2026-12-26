"""Review a scientist's brief and optional completed archive without starting a new run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .report import archive_identity, build_report
from .utils import sha256

CHECKS = ("identity", "preparation", "region", "starting_material", "agreement")


class Confirmation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    topic: str = Field(max_length=250)
    confirmed: bool


class Brief(BaseModel):
    # Accept the first Studio export. Confirmation order is fixed across both languages.
    model_config = ConfigDict(strict=True, extra="forbid")
    format: Literal["ligopt-intake-1"]
    target: str = Field(min_length=1, max_length=180)
    pdb: str | None = Field(default=None, pattern=r"^[A-Z0-9]{4}$")
    uniprot: str | None = Field(default=None, pattern=r"^[A-Z0-9]{6}([A-Z0-9]{4})?$")
    chain: str | None = Field(default=None, max_length=1)
    structure_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    protein: str | None = Field(default=None, max_length=1000)
    organism: str | None = Field(default=None, max_length=300)
    question: str = Field(max_length=3000)
    objective: Literal["scope", "review", "training", "experiment"] = "scope"
    criteria: str = Field(default="", max_length=1000)
    constraints: str = Field(default="", max_length=1000)
    sources: str = Field(default="", max_length=1000)
    decision: str = Field(default="", max_length=2000)
    rights: bool = False
    examples: bool = False
    confirmations: list[Confirmation] = Field(min_length=5, max_length=5)
    computation_started: Literal[False]


def match_identity(brief: Brief, report: dict) -> list[str]:
    shared = []
    for field in ("pdb", "uniprot"):
        expected, recorded = getattr(brief, field), report.get(field)
        if expected and recorded:
            if expected != recorded.upper():
                raise ValueError(f"Conflicting {field} identifiers in project and archive")
            shared.append(field)
    if not shared:
        raise ValueError("No common PDB or UniProt identifier. Cannot link this archive.")
    return shared


def assess_project(brief: Brief, report: dict | None) -> dict:
    linked = match_identity(brief, report) if report else []
    gaps = []
    if not brief.question.strip():
        gaps.append("question")
    if not brief.criteria.strip():
        gaps.append("criteria")
    if brief.objective == "scope":
        if not (brief.pdb or brief.uniprot or brief.structure_sha256):
            gaps.append("reference")
        gaps.extend(k for k, v in zip(CHECKS, brief.confirmations, strict=True) if not v.confirmed)
    elif brief.objective == "experiment":
        gaps.append("external_test")
    elif not report:
        gaps.append("archive")
    if brief.objective == "training":
        data = report and report["dataset"]
        if not data:
            gaps.append("split_audit")
        else:
            if not all(data["counts"].values()):
                gaps.append("incomplete_split")
            if any(data["overlaps"].values()):
                gaps.append("overlap")
        for key, ok in [
            ("sources", brief.sources.strip()),
            ("rights", brief.rights),
            ("examples", brief.examples),
            ("decision", brief.decision.strip()),
        ]:
            if not ok:
                gaps.append(key)
    if report and brief.objective == "review":
        if not report["review"]:
            gaps.append("repeat_missing")
        elif not (report["search"]["passed"] and report["review"]["passed"]):
            gaps.append("not_reproduced")
        if any(call["error"] for call in report["calls"]):
            gaps.append("call_errors")
    status = "needs_review" if gaps else "for_expert_review"
    if brief.objective == "experiment":
        status = "external_required"
    return {"status": status, "issues": gaps, "matched_fields": linked}


def _fingerprints(run: Path, assays: Path | None) -> dict:
    paths = {
        key: run / name
        for key, name in [
            ("protocol", "protocol.json"),
            ("summary", "summary.json"),
            ("candidates", "candidates.csv"),
            ("calls", "tool_calls.jsonl"),
            ("review", "review/review.json"),
            ("evidence", "assay_evidence.json"),
            ("references", "target_references.json"),
        ]
    }
    if assays is not None:
        paths["splits"] = assays
    return {name: sha256(path) for name, path in paths.items() if path.is_file()}


def find_archive(library: Path, brief: Brief) -> Path:
    """Resolve only an unambiguous identifier match. Never rank runs by outcome."""
    matches = []
    unreadable = 0
    for folder in sorted(library.iterdir()):
        if folder.is_symlink() or not folder.is_dir():
            continue
        protocol, summary = folder / "protocol.json", folder / "summary.json"
        if not protocol.is_file() or not summary.is_file():
            continue
        try:
            if json.loads(summary.read_bytes()).get("status") != "completed":
                continue
            ids = archive_identity(json.loads(protocol.read_bytes()))
        except (KeyError, TypeError, AttributeError, ValueError, OSError):
            unreadable += 1
            continue
        try:
            match_identity(brief, ids)
        except ValueError:
            continue
        matches.append(folder)
    if unreadable or len(matches) != 1:
        raise ValueError(
            f"{len(matches)} matching completed archives, {unreadable} unreadable. "
            "Choose an explicit --run after checking the source."
        )
    return matches[0]


def review_project(
    brief_path: Path,
    output: Path,
    run: Path | None = None,
    assays: Path | None = None,
    library: Path | None = None,
) -> dict:
    """Only explicit paths supplied by the operator are read. Never follow a brief's text."""
    if assays is not None and run is None and library is None:
        raise ValueError("--assays requires a completed --run or --library")
    if library is not None and run is not None:
        raise ValueError("Choose either --run or --library")
    if brief_path.stat().st_size > 2_000_000:
        raise ValueError("Project file exceeds 2 MB")
    saved = None
    fingerprints = {}
    try:
        raw = json.loads(brief_path.read_bytes())
        if isinstance(raw, dict) and raw.get("format") == "ligopt-project-1":
            saved = raw.get("report")
            fingerprints = raw.get("provenance", {})
            if saved is not None and run is None and library is None:
                raise ValueError("Supply --run to recheck a linked report against its archive")
            raw = raw.get("brief")
        if not isinstance(raw, dict) or raw.get("computation_started") is not False:
            raise ValueError("Expected a Studio intake brief")
        brief = Brief.model_validate(raw)
    except (ValidationError, json.JSONDecodeError, UnicodeError):
        raise ValueError(
            "Invalid Studio brief. Check identifiers, field types and confirmations."
        ) from None
    if not brief.target.strip():
        raise ValueError("Expected a project or target name")
    if library is not None:
        run = find_archive(library, brief)
    provenance = _fingerprints(run, assays) if run else {}
    report = build_report(run, assays) if run else None
    if run and provenance != _fingerprints(run, assays):
        raise ValueError("Archive changed during review")
    if saved is not None:
        if not isinstance(saved, dict) or not isinstance(fingerprints, dict):
            raise ValueError("Invalid saved evidence")
        if any(provenance.get(k) != v for k, v in fingerprints.items() if k != "report"):
            raise ValueError("Source files differ from the saved project")
        for key, value in report.items():
            if key == "dataset" and saved.get(key) is None:
                continue  # A first split audit can enrich an existing report.
            if saved.get(key) != value:
                raise ValueError(f"Saved report differs from the archive in {key}")
    assessment = assess_project(brief, report)
    result = {
        "format": "ligopt-project-1",
        "brief": brief.model_dump(),
        "report": report,
        "provenance": provenance,
        "assessment": assessment,
    }
    payload = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if len(payload) > 2_000_000:
        raise ValueError("Project is too large for Studio")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    return {
        **assessment,
        "report_attached": bool(report),
        "project": str(output),
        "archive": str(run) if run else None,
    }
