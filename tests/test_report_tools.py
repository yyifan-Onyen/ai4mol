from __future__ import annotations

import json
from pathlib import Path

import pytest

from ligand_opt.assessments import candidate_assay
from ligand_opt.reassessment import EXECUTABLES, reassess
from ligand_opt.target_references import identity, load_references, prepare_references
from ligand_opt.utils import sha256, write_json


def test_incomplete_reference_download_is_offline_and_target_bound(task, tmp_path, monkeypatch):
    from requests import ConnectionError

    def outage(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr("requests.Session.get", outage)
    task.target.uniprot_id = "P00520"
    path = tmp_path / "snapshot.json"
    report = prepare_references(task, path)
    assert report["status"] == "failed"
    task.target.references = path
    records = load_references(task)["sources"]
    assert records["uniprot"]["status"] == "unavailable"
    assert records["pdb"]["status"] == "skipped"
    with pytest.raises(FileExistsError):
        prepare_references(task, path)
    task.target.receptor_pdbqt.write_text("changed structure")
    with pytest.raises(ValueError, match="does not match"):
        load_references(task)


def test_pdb_mapping_does_not_choose_between_targets(task, tmp_path, monkeypatch):
    def ambiguous(*args):
        return {"proteins": [{"uniprot_ids": ["P00520"]}, {"uniprot_ids": ["P00519"]}]}

    monkeypatch.setattr("ligand_opt.target_references.pdb_record", ambiguous)
    task.target.pdb_id = "1IEP"
    result = prepare_references(task, tmp_path / "ambiguous.json")
    assert result["sources"]["pdb"] == "ok" and result["sources"]["uniprot"] == "skipped"
    task.target.uniprot_id = "P00001"
    with pytest.raises(ValueError, match="disagrees"):
        prepare_references(task, tmp_path / "mismatch.json")
    assert not (tmp_path / "mismatch.json").exists()


def test_assay_uses_frozen_baseline_and_requires_an_evaluated_edit(task):
    baseline = {"candidate_id": "c0000", "status": "ok", "score": -7, "feasible": True,
                "is_initial": True}
    candidate = dict(baseline, candidate_id="c0001", is_initial=False, score=-7.5)
    assert candidate_assay(task, baseline, candidate)["passes_computational_assay"]
    assert not candidate_assay(task, baseline, dict(candidate, status="pending"))["passes_computational_assay"]
    task.min_improvement = 0
    assert not candidate_assay(task, baseline, baseline)["passes_computational_assay"]


@pytest.fixture
def completed_run(task, tmp_path):
    from ligand_opt.chemistry import canonical

    run = tmp_path / "run"
    task.target.receptor_pdbqt.write_text("ATOM      1  CA  ALA A   1      11.000  10.000   9.000\n")
    task.target.pdb_id = "1IEP"
    smiles = canonical(task.initial_ligand.smiles)
    write_json(run / "target_references.json", {
        "schema_version": 1, "retrieved_at": "2026-11-26T00:00:00Z", "target": identity(task),
        "sources": {"pdb": {"status": "ok", "data": {
            "proteins": [{"author_chains": ["A"], "construct_sequence": "AGA"}]}}}})
    write_json(run / "protocol.json", {"task": task.model_dump(mode="json"), "seed": 42,
               "target_references_sha256": sha256(run / "target_references.json"),
               "receptor_sha256": sha256(task.target.receptor_pdbqt)})
    write_json(run / "summary.json", {"status": "completed", "task_id": task.task_id,
               "selected_candidate_id": "c0000", "best_smiles": smiles})
    candidate_dir = run / "candidates/c0000"
    write_json(candidate_dir / "request.json", {"smiles": smiles})
    write_json(candidate_dir / "docking.json", {"status": "ok"})
    return run


@pytest.mark.parametrize("backend", EXECUTABLES)
def test_prepare_cofold_uses_selected_ligand_only_once(completed_run, tmp_path, backend):
    output = tmp_path / backend
    result = reassess(completed_run, output, backend, prepare_only=True)
    assert result["status"] == "prepared" and list(result["candidates"]) == ["c0000"]
    row = result["candidates"]["c0000"]
    spec = (output / "c0000" / row["input"]).read_text()
    assert "AGA" in spec and row["smiles"] in spec
    assert not (output / "c0000/prediction").exists()


def test_predictor_exit_zero_without_structures_does_not_pass(completed_run, tmp_path):
    true = Path("/usr/bin/true")
    result = reassess(completed_run, tmp_path / "result", "boltz2", executable=true,
                      cache=tmp_path / "models")
    assert result["status"] == "failed" and "no nonempty predicted complex" in result["error"]
    assert result["candidates"]["c0000"]["status"] == "failed"
    assert json.loads((completed_run / "summary.json").read_text())["status"] == "completed"


def test_reference_tools_follow_the_frozen_session_snapshot(task, tmp_path):
    pytest.importorskip("mcp")
    from ligand_opt.mcp_tools import enabled_tools
    from ligand_opt.session import MolecularSession

    task.target.references = tmp_path / "refs.json"
    record = {"entry_id": "1IEP"}
    snapshot = {"schema_version": 1, "retrieved_at": "2026-11-26T00:00:00Z",
                "target": identity(task), "sources": {
                    "pdb": {"status": "ok", "data": record},
                    "string": {"status": "unavailable", "reason": "service offline"}}}
    write_json(task.target.references, snapshot)
    session = MolecularSession(task, tmp_path / "session", "codex", 42, None, None)
    task.target.references.write_text("{}")
    names = enabled_tools(False, session.references)
    assert "read_pdb_entry" in names
    assert "read_string_partners" not in names and "review_failures" not in names
    assert session.tool("read_pdb_entry", {})["data"] == record
    with pytest.raises(ValueError, match="unavailable"):
        session.tool("read_string_partners", {})
    assert (session.calls, session.proposals, session.tool_calls) == (0, 0, 2)
    protocol = json.loads((session.output / "protocol.json").read_text())
    assert protocol["target_references_sha256"] == sha256(session.output / "target_references.json")


def test_confidence_windows_keep_deposited_numbering():
    from ligand_opt.target_references import alphafold_page

    raw = {"models": [{"entryId": "AF-example", "residue_plddt": [[5, 70.1], [6, 80.2], [9, 60]]}]}
    result = alphafold_page(raw, 6, 3)
    assert result["models"][0]["residue_plddt"] == [[6, 80.2]]
    assert len(raw["models"][0]["residue_plddt"]) == 3
    with pytest.raises(ValueError, match="limit"):
        alphafold_page(raw, 1, 200)


def test_construct_fasta_matches_fixed_receptor_without_snapshot(completed_run, tmp_path):
    protocol = json.loads((completed_run / "protocol.json").read_text())
    del protocol["target_references_sha256"]
    write_json(completed_run / "protocol.json", protocol)
    (completed_run / "target_references.json").unlink()
    fasta = tmp_path / "chains.fa"
    fasta.write_text(">A\nAGA\n")
    result = reassess(completed_run, tmp_path / "ok", "boltz2", construct_fasta=fasta,
                      prepare_only=True)
    assert result["construct_fasta_sha256"] == sha256(fasta)
    fasta.write_text(">A\nGGG\n")
    with pytest.raises(ValueError, match="disagree"):
        reassess(completed_run, tmp_path / "bad", "boltz2", construct_fasta=fasta, prepare_only=True)
