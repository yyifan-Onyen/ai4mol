"""Freeze human or other UniProt-specific BindingDB measurements for offline tools."""

import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import requests

from .utils import utc_now, write_json

TOOL = "read_bindingdb"
DESCRIPTION = (
    "Look up historical BindingDB ligands and reported Ki, Kd, IC50 or EC50 for the chosen "
    "protein. Includes measurement bounds and provenance. No candidate or ternary validation."
)
LIMIT = 8
SCOPE = (
    "Historical measurements for the reported ligand and target context only. "
    "Keep endpoints, constructs and assays separate. No evidence of a new design's "
    "activity or ternary stability. Missing records do not imply inactivity."
)


def api_url(accession):
    if not re.fullmatch(r"[A-Z0-9]{6,10}(?:-[0-9]+)?", accession):
        raise ValueError("Invalid UniProt accession")
    return (
        "https://www.bindingdb.org/rest/getLigandsByUniprot"
        f"?uniprot={accession}&response=application/json"
    )


def summarize(accession, url, scope, rows, **metadata):
    return dict(
        accession=accession,
        url=url,
        scope=scope,
        total_rows=len(rows),
        endpoint_counts=dict(Counter(row["endpoint"] for row in rows)),
        records=rows[:LIMIT],
        truncated=len(rows) > LIMIT,
        interpretation=SCOPE,
        **metadata,
    )


def _measurement(row):
    if not isinstance(row, dict):
        raise ValueError("Invalid BindingDB measurement")
    obj = {key.removeprefix("bdb."): val for key, val in row.items()}
    endpoint = str(obj.get("affinity_type", "")).strip()
    monomer = str(obj.get("monomerid", "")).strip()
    smiles = obj.get("smiles") or obj.get("smile")
    raw = str(obj.get("affinity", "")).strip()
    value = re.fullmatch(r"(<=|>=|[<>=~≤≥])?\s*(\d*\.?\d+(?:[eE][+-]?\d+)?)\s*(?:nM)?", raw)
    if (
        not monomer.isdigit()
        or not isinstance(smiles, str)
        or not smiles.strip()
        or endpoint not in {"Ki", "Kd", "IC50", "EC50"}
        or not value
        or not 0 < float(value[2]) < math.inf
    ):
        raise ValueError("Invalid BindingDB ligand, endpoint or measurement")
    return dict(
        monomer_id=monomer,
        smiles=smiles.strip(),
        endpoint=endpoint,
        relation=value[1] or "=",
        value_nm=float(value[2]),
        **{key: obj[key] for key in ("pmid", "doi", "target", "species") if obj.get(key)},
    )


def parse_response(accession, content):
    """The singular endpoint uses a 'getLinds...' wrapper and bdb-prefixed fields."""
    url = api_url(accession)
    payload = json.loads(content) if content.strip() else ""
    if payload == "":
        return summarize(accession, url, "Empty result from BindingDB UniProt query", [])
    if not isinstance(payload, dict):
        raise ValueError("Invalid BindingDB response")
    body = payload.get("getLindsByUniprotResponse", payload.get("getLigandsByUniprotResponse"))
    if not isinstance(body, dict):
        raise ValueError("Missing BindingDB result")
    fields = {k.removeprefix("bdb."): v for k, v in body.items()}
    if fields.get("primary", accession) != accession:
        raise ValueError("BindingDB accession mismatch")
    rows = fields.get("affinities")
    if str(fields.get("hit")) == "0" and not rows:
        return summarize(accession, url, "No matches returned for this accession", [])
    if fields.get("primary") != accession or not re.fullmatch(
        r"[1-9]\d*", str(fields.get("hit", "1"))
    ):
        raise ValueError("Unconfirmed BindingDB target")
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list):
        raise ValueError("Missing BindingDB measurements")
    valid = []
    for row in rows:
        try:
            valid.append(_measurement(row))
        except ValueError:
            continue
    if rows and not valid:
        raise ValueError("No interpretable BindingDB measurements")
    return summarize(
        accession,
        url,
        "UniProt query, source order, no affinity ranking",
        valid,
        excluded_rows=len(rows) - len(valid),
    )


def fetch(client, accession):
    url = api_url(accession)
    response = client.get(url, timeout=(5, 25))
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Incomplete BindingDB response")
    content = response.content.decode("utf-8")
    parse_response(accession, content)
    return dict(
        accession=accession,
        url=url,
        retrieved_at=utc_now(),
        content=content,
        response_sha256=hashlib.sha256(response.content).hexdigest(),
    )


def unpack(snapshot, accession):
    if (
        snapshot["accession"] != accession
        or snapshot["url"] != api_url(accession)
        or not snapshot["retrieved_at"]
        or not isinstance(snapshot["content"], str)
        or hashlib.sha256(snapshot["content"].encode()).hexdigest() != snapshot["response_sha256"]
    ):
        raise ValueError("BindingDB snapshot identity or checksum mismatch")
    return dict(
        **parse_response(accession, snapshot["content"]),
        retrieved_at=snapshot["retrieved_at"],
        response_sha256=snapshot["response_sha256"],
    )


def prepare(root: Path, accessions):
    """Publish successful targets independently. Never replace a frozen response."""
    folder = root / "datasets/bindingdb/prepared"
    sources = {}
    with requests.Session() as client:
        for acc in accessions:
            api_url(acc)
            path = folder / (acc + ".json")
            try:
                if not path.exists():
                    record = fetch(client, acc)
                    folder.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        staged = Path(tmp) / path.name
                        write_json(staged, record)
                        path.hardlink_to(staged)
                data = unpack(json.loads(path.read_text()), acc)
                sources[acc] = dict(status="ok", path=str(path), total_rows=data["total_rows"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                sources[acc] = dict(status="unavailable", reason=type(exc).__name__)
    ok = sum(v["status"] == "ok" for v in sources.values())
    return dict(
        status="completed" if ok == len(sources) else "partial" if ok else "failed", sources=sources
    )
