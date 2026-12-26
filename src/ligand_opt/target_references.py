"""Prepare public target records once and serve the frozen results offline."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests

from . import bindingdb
from .models import Task
from .utils import sha256, utc_now, write_json

REFERENCE_TOOLS = {
    "read_pdb_entry": "pdb",
    "read_uniprot_record": "uniprot",
    "read_alphafold_db": "alphafold_db",
    "read_string_partners": "string",
    bindingdb.TOOL: "bindingdb",
    "read_uniref90_cluster": "uniref90",
    "read_mmseqs_alignments": "mmseqs2",
}


def identity(task: Task) -> dict:
    return {
        "pdb_id": (task.target.pdb_id or "").strip().upper() or None,
        "uniprot_id": (task.target.uniprot_id or "").strip().upper() or None,
        "receptor_sha256": sha256(task.target.receptor_pdbqt),
    }


def reference_index(directory: Path) -> dict[str, list[Path]]:
    """Index snapshots by the complete target identity, never by a protein name alone."""
    if not directory.is_dir():
        raise ValueError(f"Reference directory not found: {directory}")
    index: dict[str, list[Path]] = {}
    for path in sorted(directory.resolve().glob("*.json")):
        snapshot = json.loads(path.read_text())
        if isinstance(snapshot, dict) and "target" in snapshot and "sources" in snapshot:
            key = json.dumps(snapshot["target"], sort_keys=True)
            index.setdefault(key, []).append(path)
    return index


def bind_reference(task: Task, index: dict[str, list[Path]]) -> None:
    if task.target.references is not None:
        return
    matches = index.get(json.dumps(identity(task), sort_keys=True), [])
    if len(matches) > 1:
        raise ValueError(f"Multiple matching snapshots for {task.task_id}. Set target.references explicitly")
    if matches:
        task.target.references = matches[0]
        load_references(task)


def load_references(task: Task) -> dict:
    if task.target.references is None:
        return {}
    snapshot = json.loads(task.target.references.read_text())
    if snapshot.get("schema_version") != 1 or snapshot.get("target") != identity(task):
        raise ValueError("Reference snapshot does not match the task receptor and identifiers")
    if not snapshot.get("retrieved_at") or not isinstance(snapshot.get("sources"), dict):
        raise ValueError("Reference snapshot requires a retrieval time and source records")
    for source, record in snapshot["sources"].items():
        if source not in REFERENCE_TOOLS.values() or record.get("status") not in {
            "ok", "unavailable", "skipped"
        }:
            raise ValueError("Invalid reference source or status")
        if record["status"] == "ok" and not isinstance(record.get("data"), dict):
            raise ValueError(f"Missing reference data for {source}")
        if source == "bindingdb" and record["status"] == "ok":
            data = record["data"]
            targets = snapshot["sources"].get("pdb", {}).get("data", {}).get("proteins", [])
            ids = {u for p in targets for u in p.get("uniprot_ids", [])}
            expected = snapshot["target"]["uniprot_id"]
            if not expected and len(ids) == 1 and all(p.get("uniprot_ids") for p in targets):
                expected = next(iter(ids))
            if not expected or data.get("accession") != expected or data.get("url") != bindingdb.api_url(expected):
                raise ValueError("BindingDB reference does not match the target")
    return snapshot


def pdb_record(get, pdb_id):
    if not re.fullmatch(r"[A-Z0-9]{4}|PDB_[A-Z0-9]{8}", pdb_id):
        raise ValueError("Invalid PDB identifier")
    root = "https://data.rcsb.org/rest/v1/core"
    entry = get(f"{root}/entry/{pdb_id}")
    entities = []
    for entity_id in entry["rcsb_entry_container_identifiers"]["polymer_entity_ids"]:
        entity = get(f"{root}/polymer_entity/{pdb_id}/{entity_id}")
        ids = entity["rcsb_polymer_entity_container_identifiers"]
        if entity["entity_poly"].get("rcsb_entity_polymer_type") != "Protein":
            continue
        entities.append({
            "entity_id": entity_id, "author_chains": ids["auth_asym_ids"],
            "uniprot_ids": ids.get("uniprot_ids", []),
            "description": entity["rcsb_polymer_entity"].get("pdbx_description"),
            "construct_sequence": "".join(entity["entity_poly"]["pdbx_seq_one_letter_code_can"].split()),
        })
    return {"entry_id": entry["rcsb_id"], "title": entry["struct"]["title"],
            "methods": [x["method"] for x in entry.get("exptl", [])],
            "resolution_angstrom": entry["rcsb_entry_info"].get("resolution_combined", []),
            "proteins": entities, "coordinate_url": f"https://files.rcsb.org/download/{pdb_id}.cif"}


def uniprot_record(get, accession):
    if not re.fullmatch(r"[A-Z0-9]{6,10}(?:-[0-9]+)?", accession):
        raise ValueError("Invalid UniProt accession")
    record = get(f"https://rest.uniprot.org/uniprotkb/{accession}.json")
    organism = record["organism"]
    return {"accession": record["primaryAccession"], "entry": record["uniProtkbId"],
            "organism": organism["scientificName"], "taxon_id": organism["taxonId"],
            "sequence": record["sequence"]["value"], "entry_audit": record.get("entryAudit"),
            "string_ids": [r["id"] for r in record.get("uniProtKBCrossReferences", [])
                           if r["database"] == "STRING"],
            "features": [{k: f[k] for k in ("type", "description", "location") if k in f}
                         for f in record.get("features", []) if f["type"] in
                         {"Domain", "Active site", "Binding site", "Region"}]}


def alphafold_record(get, accession):
    rows = get(f"https://alphafold.ebi.ac.uk/api/prediction/{accession}")
    models = []
    for row in rows:
        if row.get("uniprotAccession") != accession:
            continue
        summary = {k: row[k] for k in (
            "entryId", "uniprotAccession", "latestVersion", "uniprotStart", "uniprotEnd",
            "globalMetricValue", "cifUrl", "plddtDocUrl") if k in row}
        url = row.get("plddtDocUrl", "")
        if url.startswith("https://alphafold.ebi.ac.uk/files/"):
            try:
                doc = get(url)
                summary["residue_plddt"] = list(zip(doc["residueNumber"], doc["confidenceScore"],
                                                    strict=True))
            except (requests.RequestException, ValueError, KeyError) as exc:
                summary["plddt_error"] = str(exc)
        models.append(summary)
    return {"models": models}


def alphafold_page(data, start, limit):
    if start < 1 or not 1 <= limit <= 100:
        raise ValueError("Use start_residue >= 1 and a limit from 1 to 100")
    models = []
    for row in data["models"]:
        model = {k: v for k, v in row.items() if k != "residue_plddt"}
        if "residue_plddt" in row:
            model["residue_plddt"] = [[i, v] for i, v in row["residue_plddt"]
                                      if start <= i < start + limit]
        models.append(model)
    return {"models": models, "start_residue": start, "limit": limit,
            "numbering": "Residue numbers in each archived model's confidence record"}


def string_record(get, uniprot):
    ids = uniprot["string_ids"]
    if len(ids) != 1:
        raise ValueError("UniProt does not specify one unambiguous STRING cross-reference")
    rows = get("https://string-db.org/api/json/interaction_partners", identifiers=ids[0],
               species=uniprot["taxon_id"], limit=10, caller_identity="ligand_optimization")
    partners = []
    for row in rows:
        side = "B" if row["stringId_A"] == ids[0] else "A"
        if ids[0] not in (row["stringId_A"], row["stringId_B"]):
            continue
        partners.append({"string_id": row["stringId_" + side], "name": row["preferredName_" + side],
                         "association_score": row["score"],
                         "evidence_channels": {k: row[k] for k in ("nscore", "fscore", "pscore",
                                              "ascore", "escore", "dscore", "tscore") if k in row}})
    return {"query_string_id": ids[0], "partners": partners}


def uniref_record(get, accession):
    rows = get("https://rest.uniprot.org/uniref/search",
               query=f"(uniprot_id:{accession}) AND (identity:0.9)",
               fields="id,name,count", size=10, format="json")
    return {"member_accession": accession, "clusters": rows["results"]}


def mmseqs_alignments(sequence: str, database: Path, workdir: Path):
    executable = shutil.which("mmseqs")
    if not executable:
        raise ValueError("MMseqs2 executable 'mmseqs' is missing from PATH")
    if not database.is_file():
        raise ValueError(f"Missing reference FASTA: {database}")
    fields = ["target", "pident", "evalue", "bits", "qstart", "qend", "tstart", "tend",
              "qaln", "taln"]
    with tempfile.TemporaryDirectory(prefix="mmseqs-", dir=workdir) as temp:
        root = Path(temp)
        (root / "query.fasta").write_text(f">fixed_target\n{sequence}\n")
        result = subprocess.run([
            executable, "easy-search", str(root / "query.fasta"), str(database.resolve()),
            str(root / "hits.tsv"), str(root / "tmp"), "--format-output", ",".join(fields),
            "--threads", "1", "--max-seqs", "20", "-s", "4", "-v", "1",
        ], capture_output=True, text=True, timeout=600)
        if result.returncode:
            raise ValueError(f"MMseqs2 failed: {(result.stderr or result.stdout)[-500:]}")
        hits = [dict(zip(fields, row.split("\t"), strict=True))
                for row in (root / "hits.tsv").read_text().splitlines()[:20]]
    version = subprocess.check_output([executable, "version"], text=True, timeout=10).strip()
    return {"version": version, "database": database.name, "database_sha256": sha256(database),
            "query_sha256": hashlib.sha256(sequence.encode()).hexdigest(), "alignments": hits}


def prepare_references(task: Task, output: Path, database: Path | None = None, *,
                       include_bindingdb: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(f"Reference snapshot already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    target = identity(task)
    if not (target["pdb_id"] or target["uniprot_id"]):
        raise ValueError("Target references require a PDB or UniProt identifier")
    sources: dict = {}
    with requests.Session() as client:
        def collect(name, func, argument, missing):
            trace = []
            if not argument:
                sources[name] = {"status": "skipped", "reason": missing}
                return {}
            def get(url, **params):
                response = client.get(url, params=params, timeout=(5, 20))
                trace.append({"url": response.url, "http_status": response.status_code,
                              "sha256": hashlib.sha256(response.content).hexdigest()})
                response.raise_for_status()
                return response.json()
            try:
                data = func(get, argument)
                sources[name] = {"status": "ok", "requests": trace, "data": data}
                return data
            except (requests.RequestException, ValueError, KeyError, subprocess.SubprocessError) as exc:
                sources[name] = {"status": "unavailable", "requests": trace, "reason": str(exc)}
                return {}

        pdb = collect("pdb", pdb_record, target["pdb_id"], "No PDB ID in task")
        proteins = pdb.get("proteins", [])
        accessions = {a for p in proteins for a in p["uniprot_ids"]}
        accession = target["uniprot_id"]
        if accession and accessions and accession not in accessions:
            raise ValueError("Task UniProt accession disagrees with the mapped PDB proteins")
        if not accession and len(accessions) == 1 and all(p["uniprot_ids"] for p in proteins):
            accession = next(iter(accessions))
        missing = "No explicit or uniquely mapped UniProt accession"
        uniprot = collect("uniprot", uniprot_record, accession, missing)
        collect("alphafold_db", alphafold_record, accession, missing)
        collect("uniref90", uniref_record, accession, missing)
        collect("string", string_record, uniprot, "Requires the UniProt organism and STRING ID")
        if include_bindingdb:
            def binding_records(_, acc):
                return bindingdb.unpack(bindingdb.fetch(client, acc), acc)
            data = collect("bindingdb", binding_records, accession, missing)
            if data:
                sources["bindingdb"]["requests"].append(
                    {"url": data["url"], "http_status": 200, "sha256": data["response_sha256"]}
                )
        collect("mmseqs2", lambda _, seq: mmseqs_alignments(seq, database, output.parent),
                uniprot.get("sequence") if database else None,
                "Requires a local reference FASTA and the UniProt target sequence")
    result = {"schema_version": 1, "target": target, "retrieved_at": utc_now(), "sources": sources}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "references.json"
        write_json(staged, result)
        # Publish complete JSON atomically and never replace an earlier frozen snapshot.
        output.hardlink_to(staged)
    statuses = {name: r["status"] for name, r in sources.items()}
    status = "partial" if "unavailable" in statuses.values() else "completed"
    if "ok" not in statuses.values():
        status = "failed"
    return {"output": str(output), "sources": statuses, "status": status}
