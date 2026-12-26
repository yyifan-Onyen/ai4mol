"""Question-driven, read-only evidence reviews. No model can supply executable commands."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .activity import digest
from .codex_harness import DEFAULT_CODEX_MODEL
from .design_audit import trajectory_index
from .literature import (
    DOI,
    PROVIDERS,
    UNIPROT,
    CitationError,
    doi_citation,
    lookup_citation,
    pdb_publication,
    public_identity,
)
from .report import build_report
from .utils import redact, sha256, utc_now

KEY = re.compile("[0-9a-f]{32}")
ID = re.compile(
    r"(?<![A-Z0-9])([0-9][A-Z][A-Z0-9]{2}|[A-Z][0-9][A-Z0-9]{3}[0-9](?:[A-Z0-9]{3}[0-9])?)(?![A-Z0-9])"
)
RULES = [
    (
        "scope",
        r"新设计|设计.{0,8}分子|generate.{0,30}(?:molecul|protein|binder)|new molecule|design (a|new)|"
        r"(?:设计|优化|编辑|改造).{0,12}(?:蛋白|抗体|binder)|(?:蛋白|抗体|binder).{0,12}(?:设计|优化|编辑|改造)|"
        r"(?:edit|engineer|optimi[sz]e|design)\b.{0,35}\b(?:protein|binder|antibody)|"
        r"\b(?:protein|binder|antibody)\s+(?:editing|engineering|optimization|design)",
    ),
    ("dataset", r"泄漏|泄露|划分|缺失值|数据集|训练|微调|表格|leak|dataset|training|split|csv"),
    ("citation", r"题录|文献|论文|pmid|\bdoi\b|publication|citation|literature|\bpaper\b"),
    (
        "evidence",
        r"实验|实测|证明|能否结合|是否结合|experiment|proven|demonstrate|directly binds?|binding affinity",
    ),
    ("review", r"回放|可靠|计算|复核|轨迹|报告|replay|reliab|report|repeat|review|run history"),
    ("identity", r"物种|身份|数据库|来源|编号|uniprot|organism|identity|metadata"),
]


PURPOSES = {
    "archive_review": "Check a saved report against its original ledger and repeat checks.",
    "snapshot_lookup": "Verify the identifier and source of a frozen metadata record.",
    "table_audit": "Check missing cells and shared identifiers across splits.",
    "structure_inventory": "Inspect the target or reference PDB file's record and chain counts.",
    "binder_inventory": "Inspect record and chain counts in the separate binder PDB file.",
    "binder_snapshot": "Check the binder ID against archived public identity metadata.",
    "read_pdb_entry": "Check the supplied PDB identifier and deposited title against RCSB.",
    "read_uniprot_record": "Verify the supplied accession, entry name and species against UniProt.",
    "crossref": "Verify the supplied DOI and publication title in Crossref.",
    "europe_pmc": "Find the PMID for the DOI in Europe PMC and compare any supplied PMID.",
    "pdb_publication": "Check the supplied PDB entry's primary publication and compare a supplied PMID.",
    "pubmed": "Match a user-supplied PMID to its PubMed citation.",
    "semantic-scholar": "Check that Semantic Scholar returns the same PMID.",
}
PMID_IN_TEXT = re.compile(
    r"(?<![A-Za-z0-9])PMID\s*[:：#]?\s*([1-9][0-9]{0,8})(?![A-Za-z0-9])", re.I
)
PDB_ID = re.compile(r"[0-9][A-Z0-9]{3}")
PDB_IN_TEXT = re.compile(r"(?<![A-Z0-9])PDB(?:\s+ID)?\s*[:：#]?\s*([0-9][A-Z0-9]{3})(?![A-Z0-9])")
INVENTORIES = {"structure_inventory", "binder_inventory"}
SNAPSHOTS = {"snapshot_lookup", "binder_snapshot"}
LIVE_IDENTITIES = {"read_pdb_entry", "read_uniprot_record"}
DOI_CHECKS = {"crossref", "europe_pmc"}
REMOTE_CHECKS = LIVE_IDENTITIES | DOI_CHECKS | set(PROVIDERS) | {"pdb_publication"}
CITATION_CHECKS = DOI_CHECKS | set(PROVIDERS) | {"pdb_publication"}

# A metadata lookup may be only one part of the question. Keep the evidence
# request visible even when citation/identity matched first in RULES.
CLAIM_QUESTION = re.compile(
    r"能否|可否|是否|能证明|能说明|足以|表明|证明|证实|可以确认|有没有证据|有无证据|"
    r"\b(?:does|do|did|is|are|can|could|will|prove[sd]?|establish(?:es)?|confirm(?:s|ed)?|demonstrate[sd]?)\b",
    re.I,
)
OBSERVED_EFFECT = re.compile(
    r"泛素化|降解|抑制增[殖生]|功能活性|稳定(?:性|结合|复合物)|复合物.{0,8}稳定|"
    r"\b(?:ubiquit\w*|degrad(?:e[sd]?|ation)|proliferation|functional activity|"
    r"stable (?:ternary )?complex|complex stability)\b",
    re.I,
)


def evidence_summary(events, gaps):
    """Group returned citations by explicit identifiers. Never infer independent studies."""
    groups, unlinked, returned = [], [], 0
    for event in events:
        if event["event"] != "tool.completed" or event["actor"] != "tool":
            continue
        returned += 1
        data = event["data"]
        if data["tool"] not in CITATION_CHECKS:
            continue
        record = data["observation"]
        ids = set()
        pmid = str(record.get("pmid", ""))
        doi = str(record.get("doi", "")).lower()
        if re.fullmatch(r"[1-9][0-9]{0,8}", pmid):
            ids.add("PMID " + pmid)
        if DOI.fullmatch(doi):
            ids.add("DOI " + doi)
        if not ids:
            unlinked.append(event["seq"])
            continue
        # One source may link a previously seen DOI to a previously seen PMID.
        evidence = [event["seq"]]
        separate = []
        for known, refs in groups:
            if ids & known:
                ids.update(known)
                evidence.extend(refs)
            else:
                separate.append((known, refs))
        groups = [*separate, (ids, evidence)]

    citations = []
    for ids, refs in groups:
        conflict = len(ids) > len({value.split()[0] for value in ids})
        citations.append(dict(identifiers=sorted(ids), evidence=sorted(refs), conflict=conflict))
    return dict(
        returned=returned,
        failed=sum(e["event"] == "tool.failed" for e in events),
        citations=sorted(citations, key=lambda g: g["evidence"][0]),
        unlinked=unlinked,
        claim_status="unresolved" if "experimental_evidence_required" in gaps else "not_assessed",
    )


def doi_in_text(question):
    values = set()
    for match in DOI.finditer(question):
        raw = match.group().lower().rstrip(".,;:")
        while raw.endswith(")") and raw.count(")") > raw.count("("):
            raw = raw[:-1]
        values.add(raw)
    return values


def sourced(result):
    return {**result, "retrieved_at": utc_now(), "metadata_sha256": digest(result)}


def citation(provider, pmid):
    return sourced(lookup_citation(provider, pmid))


def publication(identifier, pmid):
    return sourced(pdb_publication(identifier, pmid))


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2400)
    target: str = Field(default="", max_length=80)
    binder: str = Field(default="", max_length=120)
    ligand: str = Field(default="", max_length=120)
    constraints: str = Field(default="", max_length=800)
    archive: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$")
    previous: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$")
    engine: Literal["rules", "codex", "codex_api"] = "rules"
    pmid: str = Field(default="", pattern=r"^(?:[1-9][0-9]{0,8})?$")
    doi: str = Field(
        default="", max_length=194, pattern=r"^(?:10\.[0-9]{4,9}/[-._;()/:a-zA-Z0-9]{1,180})?$"
    )
    provider: Literal["", "pubmed", "semantic-scholar"] = ""
    table: str = Field(default="", max_length=2_000_000)
    structure: str = Field(default="", max_length=10_000_000)
    binder_structure: str = Field(default="", max_length=10_000_000)

    def state(self):
        attachments = ("structure", "binder_structure", "table")
        state = self.model_dump(exclude=set(attachments))
        if self.engine in {"codex", "codex_api"}:
            state["requested_model"] = DEFAULT_CODEX_MODEL
        state = {k: redact(v) if isinstance(v, str) else v for k, v in state.items()}
        for field in attachments:
            raw = getattr(self, field).encode()
            if raw:
                state[field] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        return state


def archives(root):
    rows = []
    for folder in (root / "runs").glob("studio_*"):
        key = folder.name[7:]
        if not KEY.fullmatch(key) or folder.is_symlink() or not (folder / "design.json").is_file():
            continue
        try:
            path = folder / "report.json"
            if path.is_symlink() or path.stat().st_size > 2000000:
                continue
            report = json.loads(path.read_text())
            if report.get("format") != "ligopt-review-1":
                continue
            rows.append(
                dict(
                    id=key,
                    pdb=report.get("pdb"),
                    uniprot=report.get("uniprot"),
                    method=report["method"],
                    time=path.stat().st_mtime,
                )
            )
        except (OSError, KeyError, ValueError, AttributeError):
            continue
    return sorted(rows, key=lambda r: r["time"], reverse=True)


def audit_table(text):
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff")), strict=True)
    cols = [s.strip().lower() for s in next(reader, [])]
    if not cols or "" in cols or len(cols) > 150 or len(set(cols)) != len(cols):
        raise ValueError("invalid_header")
    ids = next((n for n in ("compound_id", "sample_id", "id") if n in cols), None)
    missing, groups, counts = [0] * len(cols), {}, {}
    n = bad = 0
    for row in reader:
        if len(row) != len(cols) or n >= 50000:
            raise ValueError("invalid_csv")
        n += 1
        for i, value in enumerate(row):
            missing[i] += value.strip().lower() in {"", "na", "nan", "n/a", "null"}
        if "split" in cols:
            split = row[cols.index("split")].strip().lower()
            if split not in ("train", "test", "validation"):
                bad += 1
                continue
            counts[split] = counts.get(split, 0) + 1
            if ids:
                key = row[cols.index(ids)].strip()
                if key:
                    groups.setdefault(key, set()).add(split)
    if not n:
        raise ValueError("empty_csv")
    return dict(
        rows=n,
        columns=len(cols),
        missing_cells=sum(missing),
        split_counts=counts,
        invalid_splits=bad,
        identity_column=ids,
        cross_split_ids=sum(len(s) > 1 for s in groups.values()) if groups else None,
        scope="identifier_overlap_only",
        training_approved=False,
    )


def structure_summary(text):
    chains = set()
    atoms = backbone = 0
    for line in io.StringIO(text):
        if not line.startswith("ATOM  "):
            continue
        atoms += 1
        if atoms > 100000 or len(line.rstrip("\r\n")) < 54:
            raise ValueError("invalid_pdb")
        try:
            valid = all(math.isfinite(float(line[n : n + 8])) for n in (30, 38, 46))
        except ValueError as exc:
            raise ValueError("invalid_pdb") from exc
        if not valid or not line[21].isascii() or not line[21].isprintable():
            raise ValueError("invalid_pdb")
        chains.add(line[21])
        backbone += line[12:16].strip() == "CA"
    if not atoms:
        raise ValueError("invalid_pdb")
    return dict(
        atom_records=atoms,
        chains=sorted(chains),
        backbone_points=backbone,
        scope="file_inventory_only",
    )


def record(root, identifier):
    """Restrict the inspector to the archived bibliographic and identity fields."""
    matches = []
    for file in (root / "datasets/target-references/prepared").glob("*.json"):
        if file.is_symlink():
            continue
        value = json.loads(file.read_text())
        if not isinstance(value, dict) or "sources" not in value:
            continue
        key, fields, identity = (
            ("pdb", ("entry_id", "title", "methods", "resolution_angstrom"), "entry_id")
            if len(identifier) == 4
            else ("uniprot", ("accession", "entry", "organism", "taxon_id"), "accession")
        )
        source = value["sources"].get(key, {})
        data = source.get("data", {})
        if source.get("status") != "ok" or data.get(identity) != identifier:
            continue
        if value.get("target", {}).get("pdb_id" if key == "pdb" else "uniprot_id") not in (
            None,
            identifier,
        ):
            continue
        matches.append(
            dict(
                source=key,
                snapshot_sha256=sha256(file),
                retrieved_at=value.get("retrieved_at"),
                record={k: data[k] for k in fields if k in data},
                provenance=[
                    {k: r.get(k) for k in ("url", "sha256", "http_status")}
                    for r in source.get("requests", [])
                ][:3],
            )
        )
    if not matches:
        return {"identifier": identifier, "found": False}
    return {
        "identifier": identifier,
        "found": True,
        "versions": len(matches),
        **max(matches, key=lambda row: (str(row["retrieved_at"]), row["snapshot_sha256"])),
    }


def review_archive(root, key, identifier):
    folder = root / "runs" / ("studio_" + key)
    if not KEY.fullmatch(key) or folder.is_symlink():
        raise ValueError("invalid_archive")
    report = build_report(folder / "run")
    if report != json.loads((folder / "report.json").read_text()):
        raise ValueError("report_mismatch")
    if identifier and identifier not in (report.get("pdb"), report.get("uniprot")):
        raise ValueError("identity_conflict")
    index = trajectory_index(folder) if (folder / "trajectory_index.json").is_file() else None
    summary = json.loads((folder / "run/summary.json").read_text())
    review = report.get("review") or {}
    rounds = report.get("funnel", {}).get("rounds", [])
    return dict(
        archive=key,
        method=report["method"],
        source_actor=summary.get("tool_caller"),
        pdb=report.get("pdb"),
        uniprot=report.get("uniprot"),
        report_sha256=sha256(folder / "report.json"),
        indexed=bool(index),
        selected=report["selected"],
        baseline=report["baseline"],
        search=report["search"],
        repeats=review.get("trials", []),
        review_passed=review.get("passed"),
        rounds=rounds,
        enabled=len(report["available"]),
        used=len({r["tool"] for r in report["calls"]}),
        errors=sum(r["error"] for r in report["calls"]),
        evidence=report["evidence"],
        experimentally_validated=False,
        calls=report["calls"],
    )


def decide(name, result):
    if name == "archive_review":
        if result["selected"] == result["baseline"]:
            return "baseline_retained"
        if result["review_passed"] is None:
            return "review_missing"
        return (
            "checks_passed"
            if result["search"]["passed"] and result["review_passed"]
            else "checks_failed"
        )
    if name == "table_audit":
        if result["cross_split_ids"]:
            return "overlap_detected"
        if (
            result["cross_split_ids"] is None
            or not result["split_counts"].get("train")
            or len(result["split_counts"]) < 2
        ):
            return "split_unverified"
        return (
            "incomplete_table"
            if result["missing_cells"] or result["invalid_splits"]
            else "ids_disjoint"
        )
    if name in SNAPSHOTS:
        return "record_found" if result["found"] else "record_missing"
    if name in LIVE_IDENTITIES:
        return "public_record_found"
    if name in DOI_CHECKS:
        if name == "europe_pmc" and result.get("expected_pmid"):
            return "doi_pmid_match" if result["match"] else "doi_pmid_conflict"
        return "doi_found"
    if name == "pdb_publication":
        if not result["expected_pmid"]:
            return "publication_found"
        if result["match"] is None:
            return "citation_id_missing"
        return "citation_match" if result["match"] else "citation_conflict"
    return "file_inventoried" if name in INVENTORIES else "citation_found"


class Stopped(Exception):
    pass


class Review:
    def __init__(self, journal, root, key, task):
        self.journal, self.root, self.key, self.task = journal, root, key, task

    def emit(self, event, stage, data, **meta):
        seq = self.journal.emit(self.key, event, stage, data, **meta)
        if seq is None:
            raise Stopped
        return seq

    def run(self):
        try:
            self.execute()
        except Stopped:
            pass
        except Exception as exc:
            self.journal.emit(
                self.key, "task.failed", "report", {"reason": type(exc).__name__}, status="failed"
            )

    def execute(self):
        q = self.task
        state = q.state()
        binder = q.binder.strip().upper()
        binder_id = binder if ID.fullmatch(binder) or PDB_ID.fullmatch(binder) else ""
        dois = doi_in_text(q.question)
        if q.doi:
            dois.add(q.doi.lower())
        doi = next(iter(dois)) if len(dois) == 1 else ""
        text = DOI.sub(" ", q.question).upper()
        ids = (set(ID.findall(text)) | set(PDB_IN_TEXT.findall(text))) - {binder_id}
        cited = set(PMID_IN_TEXT.findall(text))
        pmid = q.pmid or (next(iter(cited)) if len(cited) == 1 else "")
        target = q.target.strip().upper()
        target_id = target if ID.fullmatch(target) or PDB_ID.fullmatch(target) else ""
        identifier = target_id or (next(iter(ids)) if len(ids) == 1 else "")
        has_files = bool(q.structure or q.binder_structure)
        objective = next(
            (name for name, regex in RULES if re.search(regex, q.question, re.I)), None
        )
        selected = objective or "scope"
        if not objective:
            if q.table:
                selected = "dataset"
            elif q.archive:
                selected = "review"
            elif pmid or dois:
                selected = "citation"
            elif q.target or has_files or binder_id or ids:
                selected = "identity"
        if selected == "review" and has_files and not q.archive and not identifier:
            selected = "identity"
        rows = archives(self.root)
        archive = next((r for r in rows if r["id"] == q.archive), None)
        matching = [r for r in rows if identifier and identifier in (r["uniprot"], r["pdb"])]
        gaps = []
        if len(dois) > 1:
            gaps.append("ambiguous_doi")
        if (len(cited) > 1 and not q.pmid) or (q.pmid and cited and q.pmid not in cited):
            gaps.append("ambiguous_pmid")
            pmid = ""
        if q.binder_structure and q.structure and state["binder_structure"] == state["structure"]:
            gaps.append("duplicate_structure")
        if len(ids) > 1 and not target_id:
            gaps.append("ambiguous_id")
        if target_id and ids and target_id not in ids:
            gaps.append("target_conflict")
            identifier = ""
        if q.archive and not archive:
            gaps.append("archive_missing")
        if not q.archive and selected in {"review", "evidence"}:
            if len(matching) == 1:
                archive = matching[0]
            elif len(matching) > 1:
                gaps.append("choose_archive")
        if archive and identifier and identifier not in (archive["pdb"], archive["uniprot"]):
            gaps.append("identity_conflict")
            archive = None
        if archive and not identifier:
            identifier = archive["uniprot"] or archive["pdb"]
        if selected == "review" and not archive and not gaps:
            gaps.append("archive_missing")
        if selected == "identity" and not identifier and not has_files and not binder_id:
            gaps.append("identifier_missing")
        if selected == "dataset" and not q.table:
            gaps.append("table_missing")
        if selected == "evidence" or (
            selected != "scope"
            and (
                re.search(
                    r"能否结合|是否结合|直接结合|荧光变化|direct(?:ly)? bind|binding affinity|fluorescence change",
                    q.question,
                    re.I,
                )
                or (CLAIM_QUESTION.search(q.question) and OBSERVED_EFFECT.search(q.question))
            )
        ):
            gaps.append("experimental_evidence_required")
        if (
            (target and not (target_id or q.structure))
            or (binder and not (binder_id or q.binder_structure))
            or q.ligand
        ):
            gaps.append("context_only")
        offline = bool(
            re.search(
                r"不联网|不要联网|禁止联网|仅本地|离线|offline|no network|local only|不要外传|do not send|no external",
                q.question + " " + q.constraints,
                re.I,
            )
        )
        steps = []
        model_requested = q.engine in {"codex", "codex_api"}
        if archive and "ambiguous_id" not in gaps and "target_conflict" not in gaps:
            steps.append(
                (
                    "archive_review",
                    {"archive": archive["id"], "identifier": identifier},
                    "replay",
                    lambda: review_archive(self.root, archive["id"], identifier),
                )
            )
        use_identifier = identifier and not {
            "ambiguous_id",
            "identity_conflict",
            "target_conflict",
        }.intersection(gaps)
        paper_check = bool(
            use_identifier and PDB_ID.fullmatch(identifier) and (selected == "citation" or pmid)
        )
        if use_identifier and not (paper_check and selected == "citation"):
            steps.append(
                (
                    "snapshot_lookup",
                    {"identifier": identifier},
                    "snapshot",
                    lambda: record(self.root, identifier),
                )
            )
        if binder_id:
            steps.append(
                (
                    "binder_snapshot",
                    {"identifier": binder_id},
                    "snapshot",
                    lambda: record(self.root, binder_id),
                )
            )
        # Keep identity checks bound to one provided public record. Local archives
        # and uploaded file contents are never used to infer an external query.
        if selected == "identity" and model_requested and not offline and not archive:
            public_id = identifier if use_identifier else binder_id if not identifier else ""
            if PDB_ID.fullmatch(public_id) or UNIPROT.fullmatch(public_id):
                name = "read_pdb_entry" if PDB_ID.fullmatch(public_id) else "read_uniprot_record"
                role = "target" if use_identifier else "binder"
                steps.append(
                    (
                        name,
                        {"identifier": public_id, "role": role},
                        "live",
                        lambda: sourced(public_identity(public_id)),
                    )
                )
        if q.table:
            steps.append(("table_audit", state["table"], "live", lambda: audit_table(q.table)))
        if q.structure:
            steps.append(
                (
                    "structure_inventory",
                    state["structure"],
                    "live",
                    lambda: structure_summary(q.structure),
                )
            )
        if q.binder_structure:
            steps.append(
                (
                    "binder_inventory",
                    state["binder_structure"],
                    "live",
                    lambda: structure_summary(q.binder_structure),
                )
            )
        if (
            selected == "citation"
            and not pmid
            and not dois
            and not paper_check
            and "ambiguous_pmid" not in gaps
        ):
            gaps.append("citation_input_required")
        if (pmid or paper_check or doi) and offline:
            gaps.append("offline")
        elif objective != "scope":
            if doi:
                steps.append(
                    (
                        "crossref",
                        {"doi": doi},
                        "live",
                        lambda: sourced(doi_citation("crossref", doi)),
                    )
                )
                steps.append(
                    (
                        "europe_pmc",
                        {"doi": doi, "pmid": pmid},
                        "live",
                        lambda: sourced(doi_citation("europe_pmc", doi, pmid)),
                    )
                )
            if paper_check:
                steps.append(
                    (
                        "pdb_publication",
                        {"identifier": identifier, "pmid": pmid},
                        "live",
                        lambda: publication(identifier, pmid),
                    )
                )
            if pmid:
                providers = (
                    (q.provider,)
                    if q.provider
                    else PROVIDERS
                    if q.engine != "rules"
                    else ("pubmed",)
                )
                for provider in providers:
                    steps.append(
                        (
                            provider,
                            {"pmid": pmid},
                            "live",
                            lambda provider=provider: citation(provider, pmid),
                        )
                    )
        if selected == "scope" and (objective == "scope" or not steps) and not gaps:
            gaps.append("scope_required")
        if q.constraints.strip() and not offline:
            gaps.append("constraints_for_review")
        if selected == "dataset":
            steps.sort(key=lambda step: step[0] != "table_audit")
        if selected == "identity":
            steps.sort(key=lambda step: step[0] != "snapshot_lookup")
        if objective == "scope":
            steps = []
            if "scope_required" not in gaps:
                gaps.append("scope_required")
        if offline and model_requested:
            # Local file checks can run privately. Never start an external agent here.
            if not (has_files or q.table):
                steps = []
                if "offline" not in gaps:
                    gaps.append("offline")
        self.emit(
            "question.parsed",
            "understand",
            dict(
                objective=selected,
                resolution="explicit_terms" if objective else "default",
                target=redact(identifier),
                binder=redact(binder_id),
                archive=archive and archive["id"],
                gaps=gaps,
                available_checks=[step[0] for step in steps],
                constraints_applied="offline" if offline else "supplied_ids_only",
                engine=q.engine,
                planner="none"
                if not steps
                else "model"
                if model_requested and not offline
                else "rule",
            ),
        )
        if not steps:
            return self.finish(selected, [], gaps or ["scope_required"])
        if model_requested and not offline:
            from .review_agent import run_review

            return run_review(self, selected, steps, gaps)
        plan = [name for name, *_ in steps]
        plan_id = self.emit("plan.created", "plan", dict(steps=plan, gaps=gaps, objective=selected))
        findings = []
        for step in steps:
            finding, plan_id = self.observe(step, plan, plan_id, gaps)
            findings.append(finding)
        self.finish(selected, findings, gaps)

    def observe(self, step, plan, plan_id, gaps, actor="rule"):
        name, params, origin, call = step
        action = self.emit(
            "tool.started",
            name,
            {"tool": name, "input": params, "purpose": PURPOSES[name]},
            actor=actor,
            parent=plan_id,
            origin=origin,
        )
        started = time.monotonic()
        try:
            result = call()
            check = decide(name, result)
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
            csv.Error,
            IndexError,
            AttributeError,
        ) as exc:
            check = (
                str(exc)
                if isinstance(exc, CitationError)
                or str(exc)
                in {
                    "invalid_archive",
                    "identity_conflict",
                    "invalid_header",
                    "invalid_csv",
                    "invalid_pdb",
                    "empty_csv",
                    "report_mismatch",
                    "citation_absent",
                }
                else "verification_failed"
            )
            observation = self.emit(
                "tool.failed",
                name,
                dict(
                    tool=name,
                    reason=check,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                ),
                origin=origin,
                actor="tool",
                parent=action,
            )
            gaps.append(check)
            if actor == "rule":
                plan_id = self.emit(
                    "plan.revised",
                    "plan",
                    dict(
                        steps=plan,
                        skipped=name,
                        reason=check,
                        remaining=plan[plan.index(name) + 1 :],
                    ),
                    parent=observation,
                )
        else:
            observation = self.emit(
                "tool.completed",
                name,
                dict(
                    tool=name,
                    observation=result,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                ),
                actor="tool",
                parent=action,
                origin=origin,
            )
            if check in {
                "record_missing",
                "split_unverified",
                "review_missing",
                "incomplete_table",
                "citation_id_missing",
                "citation_conflict",
                "doi_pmid_conflict",
            }:
                gaps.append(check)
        finding = dict(tool=name, verdict=check, evidence=observation)
        decision = self.emit("decision.recorded", name, finding, parent=observation)
        return {**finding, "decision": decision}, plan_id

    def finish(self, selected, findings, gaps):
        q = self.task
        gaps = list(dict.fromkeys(gaps))
        summary = evidence_summary(self.journal.read(self.key)["events"], gaps)
        if any(group["conflict"] for group in summary["citations"]):
            gaps.append("source_id_conflict")
        self.emit("feedback.recorded", "report", {"gaps": gaps, "checks": len(findings)})
        status = "needs_input" if gaps else "completed"
        self.emit(
            "task." + status,
            "report",
            dict(
                objective=selected,
                findings=findings,
                evidence_summary=summary,
                gaps=gaps,
                experimentally_validated=False,
                training_approved=False,
                inputs_sha256=digest(q.state()),
            ),
            status=status,
        )
