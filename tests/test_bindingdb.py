"""Offline fixtures for BindingDB transport, identity and evidence handling."""

import json

import pytest
import requests

from ligand_opt import bindingdb
from ligand_opt.cli import execute, parser
from ligand_opt.mcp_tools import create_mcp
from ligand_opt.openai_api import _invoke
from ligand_opt.pair_references import ProteinSources
from ligand_opt.session import MolecularSession
from ligand_opt.target_references import load_references, prepare_references

ROW = {
    "bdb.monomerid": 1234,
    "bdb.smile": "CCO",
    "bdb.affinity_type": "Kd",
    "bdb.affinity": " > 2.5E+2",
}


def payload(acc, rows):
    return json.dumps(
        {
            "getLindsByUniprotResponse": {
                "bdb.primary": acc,
                "bdb.hit": str(len(rows) if isinstance(rows, list) else 1),
                "bdb.affinities": rows,
            }
        }
    )


def response(content, url):
    result = requests.Response()
    result.status_code = 200
    result._content = content.encode()
    result.url = url
    return result


def test_bindingdb_response_is_bounded_keeps_endpoints_and_censoring():
    extra = {**ROW, "bdb.affinity_type": "Ki", "bdb.affinity": "<0.5"}
    raw = payload("Q96SW2", [ROW, extra] * 5 + [{**ROW, "bdb.affinity": "invalid"}])
    data = bindingdb.parse_response("Q96SW2", raw)
    assert data["total_rows"] == 10 and data["truncated"] and data["excluded_rows"] == 1
    assert data["endpoint_counts"] == {"Ki": 5, "Kd": 5}
    assert len(data["records"]) == bindingdb.LIMIT
    assert data["records"][0] == dict(
        monomer_id="1234", smiles="CCO", endpoint="Kd", relation=">", value_nm=250
    )
    assert data["records"][1]["relation"] == "<"
    assert bindingdb.parse_response("P25490", "")["records"] == []
    assert bindingdb.parse_response("P25490", payload("P25490", []))["records"] == []
    with pytest.raises(ValueError, match="mismatch"):
        bindingdb.parse_response("P25490", raw)


@pytest.mark.parametrize(
    "body",
    [
        "<html>error</html>",
        "{}",
        payload("Q96SW2", [{**ROW, "bdb.affinity": "NaN"}]),
        payload("Q96SW2", [{**ROW, "bdb.affinity": "-1"}]),
    ],
)
def test_errors_cannot_turn_into_a_negative_measurement(body):
    with pytest.raises(ValueError):
        bindingdb.parse_response("Q96SW2", body)


def test_prepare_pair_and_read_immutable_snapshot(tmp_path, monkeypatch):
    seen = []

    def get(self, url, **kw):
        seen.append(url)
        if url == bindingdb.api_url("P25490"):
            raise requests.ConnectionError()
        assert url == bindingdb.api_url("Q96SW2")
        return response(payload("Q96SW2", ROW), url)

    monkeypatch.setattr("requests.Session.get", get)
    data = tmp_path / "datasets/crbn_yy1"
    (data / "raw").mkdir(parents=True)
    (data / "raw/Q96SW2.json").write_text(
        json.dumps(
            {
                "primaryAccession": "Q96SW2",
                "uniProtkbId": "TEST_HUMAN",
                "genes": [{"geneName": {"value": "CRBN"}}],
                "organism": {"scientificName": "Homo sapiens", "taxonId": 9606},
                "sequence": {"value": "ABC"},
                "uniProtKBCrossReferences": [],
            }
        )
    )
    before = ProteinSources(data, {})
    args = parser().parse_args(["prepare-bindingdb", "--data-root", str(tmp_path)])
    status = execute(args)
    assert status["status"] == "partial"
    assert status["sources"]["P25490"]["status"] == "unavailable"
    assert status["sources"]["Q96SW2"]["total_rows"] == 1
    assert not (tmp_path / "datasets/bindingdb/prepared/P25490.json").exists()
    assert bindingdb.prepare(tmp_path, ["Q96SW2"])["status"] == "completed" and len(seen) == 2
    sources = ProteinSources(data, {})
    assert sources.digest != before.digest
    result = sources.lookup("read_bindingdb", "CRBN")
    assert result["status"] == "ok" and result["data"]["records"][0]["relation"] == ">"
    assert result["data"]["response_sha256"] and result["files"][-1]["sha256"]
    path = tmp_path / "datasets/bindingdb/prepared/Q96SW2.json"
    path.write_text(path.read_text().replace("2.5E+2", "2.5E+3"))
    for source in (sources, ProteinSources(data, {})):
        bad = source.lookup("read_bindingdb", "CRBN")
        assert bad["status"] == "unavailable" and "data" not in bad


def test_single_target_snapshot_is_opt_in_and_target_bound(task, tmp_path, monkeypatch):
    def get(self, url, **kw):
        if url == bindingdb.api_url("P00520"):
            return response(payload("P00520", ROW), url)
        raise requests.ConnectionError()

    monkeypatch.setattr("requests.Session.get", get)
    task.target.uniprot_id = "P00520"
    output = tmp_path / "references.json"
    assert "bindingdb" not in prepare_references(task, tmp_path / "default.json")["sources"]
    summary = prepare_references(task, output, include_bindingdb=True)
    assert summary["sources"]["bindingdb"] == "ok"
    task.target.references = output
    session = MolecularSession(task, tmp_path / "s", "codex", 42, None, None)
    result = _invoke(create_mcp(session), "read_bindingdb", {}, None)
    assert result["data"]["accession"] == "P00520" and result["evidence_id"] == 1
    assert result["requests"][0]["sha256"] == result["data"]["response_sha256"]
    snap = json.loads(output.read_text())
    snap["sources"]["bindingdb"]["data"]["accession"] = "Q96SW2"
    output.write_text(json.dumps(snap))
    with pytest.raises(ValueError, match="does not match"):
        load_references(task)
