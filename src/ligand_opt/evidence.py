"""Local, target-bound evidence for the molecular session. No online lookups."""
from __future__ import annotations

import csv
import io
import json
import math
from hashlib import sha256

from rdkit import DataStructs

from .chemistry import FINGERPRINT, canonical, molecule
from .models import Task
from .target_references import REFERENCE_TOOLS, load_references

ASSAY_TOOL = "search_assay_evidence"


def _assay_rows(task: Task, references: dict) -> dict:
    path = task.target.assays
    if path is None:
        return {}
    target_id = task.target.assay_target_id
    # fetch-chembl writes the target/UniProt mapping next to the downloaded CSV.
    provenance = path.with_name("provenance.json")
    metadata = json.loads(provenance.read_text()) if provenance.is_file() else {}
    accession = task.target.uniprot_id or (
        references.get("sources", {}).get("uniprot", {}).get("data", {}).get("accession")
    )
    if metadata.get("target_id") and metadata.get("uniprot"):
        if accession and accession.upper() != metadata["uniprot"].upper():
            raise ValueError("Assay provenance UniProt does not match the task")
        if target_id and target_id != metadata["target_id"]:
            raise ValueError("Assay provenance does not match assay_target_id")
        if accession:
            target_id = metadata["target_id"]
    if not target_id:
        raise ValueError("Set target.assay_target_id or supply matching UniProt assay provenance")

    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    fields = {"target_id", "assay_id", "compound_id", "endpoint", "smiles", "value_nm", "split"}
    if not fields.issubset(reader.fieldnames or []):
        raise ValueError("Expected a curated, split assay CSV with value_nm")
    rows = []
    train, excluded, excluded_ids = set(), set(), set()
    compounds = {}
    for line, row in enumerate(reader, 2):
        if row["target_id"] != target_id:
            continue
        # Detect cross-split identity collisions without reading held-out measurements.
        smiles = canonical(row["smiles"])
        compound = row["compound_id"]
        if row["split"] != "train":
            excluded.add(smiles)
            excluded_ids.add(compound)
            continue
        train.add(smiles)
        if not compound or not row["assay_id"] or row["endpoint"] not in {"Kd", "Ki", "IC50"}:
            raise ValueError(f"Invalid training assay identity or endpoint at row {line}")
        if compounds.setdefault(compound, smiles) != smiles:
            raise ValueError(f"Conflicting training compound identity at row {line}")
        value = float(row["value_nm"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid training measurement at row {line}")
        rows.append({"source_row": line, "compound_id": compound, "smiles": smiles,
                     "assay_id": row["assay_id"], "endpoint": row["endpoint"], "value_nm": value})
    if train & excluded or compounds.keys() & excluded_ids:
        raise ValueError("Same target/ligand appears across training and excluded splits")
    if not rows:
        raise ValueError("No train rows for this assay target")
    return {"target_id": target_id, "split": "train", "source_sha256": sha256(raw).hexdigest(),
            "mapping": "task" if task.target.assay_target_id else "uniprot_provenance",
            "uniprot": accession,
            "rows": rows}


class Evidence:
    """Freeze the visible records, and resolve citations to successful reads in this run."""

    def __init__(self, task: Task):
        self.mode = task.codex.evidence_mode
        self.references = load_references(task) if self.mode != "off" else {}
        self.assays = _assay_rows(task, self.references) if self.mode != "off" else {}
        self.tools = [name for name, source in REFERENCE_TOOLS.items()
                      if self.references.get("sources", {}).get(source, {}).get("status") == "ok"]
        if self.mode == "required" and not (self.tools or self.assays):
            raise ValueError("Required evidence unavailable. Attach a matching snapshot or train assays")
        self.reads: dict[int, dict] = {}
        self.fingerprints = [FINGERPRINT.GetFingerprint(molecule(r["smiles"]))
                             for r in self.assays.get("rows", [])]

    def context(self) -> dict:
        sources = {k: v for k, v in self.references.get("sources", {}).items() if v["status"] == "ok"}
        pdb = sources.get("pdb", {}).get("data", {})
        uniprot = sources.get("uniprot", {}).get("data", {})
        return {
            "mode": self.mode, "reference_tools": self.tools,
            "structure": {k: pdb[k] for k in ("entry_id", "methods", "resolution_angstrom") if k in pdb},
            "protein": {k: uniprot[k] for k in ("accession", "entry", "organism") if k in uniprot},
            "assays": ({"tool": ASSAY_TOOL, "target_id": self.assays["target_id"],
                        "split": "train", "rows": len(self.fingerprints)} if self.assays else None),
            "reads": list(self.reads.values()),
        }

    def search(self, candidate: dict, limit: int, min_similarity: float) -> dict:
        if not self.assays:
            raise ValueError("No training assays attached to this task")
        if (type(limit) is not int or not 1 <= limit <= 20 or
                type(min_similarity) not in (float, int) or not 0 <= min_similarity <= 1):
            raise ValueError("Use limit 1–20 and min_similarity 0–1")
        query = canonical(candidate["smiles"])
        fp = FINGERPRINT.GetFingerprint(molecule(query))
        scores = DataStructs.BulkTanimotoSimilarity(fp, self.fingerprints)
        hits = [{**self.assays["rows"][i], "similarity": scores[i]}
                for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:limit]
                if scores[i] >= min_similarity]
        return {"candidate_id": candidate["candidate_id"], "target_id": self.assays["target_id"],
                "split": "train", "source_sha256": self.assays["source_sha256"],
                "min_similarity": min_similarity, "hit_count": len(hits), "hits": hits,
                "exact_parent_rows": [r["source_row"] for r in hits if r["smiles"] == query],
                "unique_ligands": len({row["smiles"] for row in hits}),
                "assay_endpoint_groups": len({(row["assay_id"], row["endpoint"]) for row in hits}),
                "interpretation": "Only exact_parent_rows have the parent's canonical SMILES. "
                                  "All other hits are neighbors, even at fingerprint similarity 1. "
                                  "Compare measurements only within one assay and endpoint. "
                                  "These rows do not measure the proposed edit."}

    def record(self, index: int, name: str, result: dict) -> dict:
        entry = {"evidence_id": index, "tool": name}
        if name == ASSAY_TOOL:
            entry.update(candidate_id=result["candidate_id"],
                         source_rows=[row["source_row"] for row in result["hits"]])
        else:
            entry["source"] = REFERENCE_TOOLS[name]
            if "protein" in result:
                entry.update(protein=result["protein"], accession=result["accession"], url=result["url"])
        self.reads[index] = entry
        result["evidence_id"] = index
        return entry

    def citations(self, parent_id: str, ids: list[int], note: str) -> list[dict]:
        if not isinstance(ids, list) or any(type(i) is not int or i not in self.reads for i in ids):
            raise ValueError("Use evidence_ids from successful reads in this session")
        entries = [self.reads[i] for i in dict.fromkeys(ids)]
        if any(e.get("candidate_id", parent_id) != parent_id for e in entries):
            raise ValueError("Assay evidence must have been retrieved for this parent")
        if self.mode == "required":
            if self.tools and not any(e["tool"] in self.tools for e in entries):
                raise ValueError(f"Read and cite one target reference in evidence_ids: {self.tools}")
            if self.assays and not any(e["tool"] == ASSAY_TOOL for e in entries):
                raise ValueError(f"Call {ASSAY_TOOL} for this parent and cite its evidence_id")
        if not isinstance(note, str) or (entries and not note.strip()):
            raise ValueError("Explain the use or limitations of the cited reads in evidence_note")
        return entries
