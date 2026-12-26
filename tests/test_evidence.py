"""Retrieval, split isolation, grounded proposals and offline MCP integration."""
from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from ligand_opt.cli import execute, parser
from ligand_opt.evidence import ASSAY_TOOL, Evidence
from ligand_opt.session import MolecularSession
from ligand_opt.target_references import identity
from ligand_opt.utils import sha256, write_json


def snapshot(task, path):
    write_json(path, {"schema_version": 1, "target": identity(task), "retrieved_at": "2026-12-01",
                      "sources": {"pdb": {"status": "ok", "data": {"entry_id": "TEST"}},
                                  "uniprot": {"status": "unavailable"}}})
    return path


@pytest.fixture
def configured(task, tmp_path):
    task.target.uniprot_id = "P12345"
    task.target.references = snapshot(task, tmp_path / "reference.json")
    task.target.assays = tmp_path / "split.csv"
    write_json(tmp_path / "provenance.json", {"target_id": "T", "uniprot": "P12345"})
    task.target.assays.write_text(
        "target_id,assay_id,compound_id,endpoint,smiles,value_nm,split\n"
        "T,A,far,IC50,CCO,1,train\n"
        "T,A,match,Ki,CCOc1ccccc1,25,train\n"
        "T,A,heldout,Ki,CCN,9999,test\n"
        "T,A,otherheld,Ki,CCCl,9999,validation\n"
        "T,A,raw,Ki,CCF,9999,unassigned\n"
        "other,A,wrong,Ki,CCOc1ccccc1,9999,train\n"
    )
    task.codex.evidence_mode = "required"
    task.budget.max_docking_evaluations = 3
    return task


@pytest.fixture
def session(configured, tmp_path):
    def dock(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        file = directory / "best.sdf"
        file.write_text("fixture")
        return {"status": "ok", "score": -6 - int(directory.name[1:]), "pose_sdf": str(file)}
    s = MolecularSession(configured, tmp_path / "run", "codex", 42, dock, lambda _: {})
    s.initialize()
    return s


def edit(parent="initial", ids=None):
    return {"parent_id": parent, "evidence_ids": ids or [], "evidence_note": "Record limits checked",
            "edits": [{"operation": "attach", "fragment_smiles": "[*]F",
                       "atom_index": 0, "rationale": "fixture"}]}


def test_train_only_frozen_query_ranked_by_similarity(session):
    path = session.output / "assay_evidence.json"
    frozen = json.loads(path.read_text())
    assert [row["compound_id"] for row in frozen["rows"]] == ["far", "match"]
    assert "9999" not in path.read_text()
    assert frozen["source_sha256"] == sha256(session.task.target.assays)
    assert json.loads((session.output / "protocol.json").read_text())["assay_evidence_sha256"] == sha256(path)
    session.task.target.assays.write_text("changed")
    result = session.tool(ASSAY_TOOL, {"limit": 1, "min_similarity": 0})
    assert result["hits"][0]["compound_id"] == "match"
    assert result["hits"][0]["source_row"] == 3
    assert result["hits"][0]["similarity"] == 1
    assert result["exact_parent_rows"] == [3]
    assert result["target_id"] == "T" and result["split"] == "train"
    with pytest.raises(ValueError, match="limit"):
        session.tool(ASSAY_TOOL, {"limit": 21})
    assert (session.calls, session.steps, session.proposals, session.tool_calls) == (1, 0, 0, 2)


def test_proposals_bind_real_evidence_and_final_check(session):
    s = session
    with pytest.raises(ValueError, match="target reference"):
        s.tool("edit_ligand", edit())
    with pytest.raises(ValueError, match="unavailable"):
        s.tool("read_uniprot_record", {})
    with pytest.raises(ValueError, match="successful reads"):
        s.tool("edit_ligand", edit(ids=[2]))
    pdb = s.tool("read_pdb_entry", {})["evidence_id"]
    with pytest.raises(ValueError, match=ASSAY_TOOL):
        s.tool("edit_ligand", edit(ids=[pdb]))
    lookup = s.tool(ASSAY_TOOL, {})["evidence_id"]
    batch = edit(ids=[pdb, lookup])
    with pytest.raises(ValueError, match="evidence_note"):
        s.tool("edit_ligand", {**batch, "evidence_note": " "})
    assert s.steps == s.proposals == 0
    first = s.tool("edit_ligand", batch)["candidates"][0]["candidate_id"]
    s.tool("check_candidate_assay", {"candidate_id": first})  # still pending
    s.tool("evaluate_candidate", {"candidate_id": first})
    s.tool("evaluate_candidate", {"candidate_id": first})
    with pytest.raises(ValueError, match="this parent"):
        s.tool("edit_ligand", {**batch, "parent_id": "best"})
    s.tool("check_candidate_assay", {"candidate_id": "initial"})
    with pytest.raises(ValueError, match="check_candidate_assay"):
        s.tool("submit_candidate", {"candidate_id": first})
    s.tool("check_candidate_assay", {"candidate_id": "best"})
    s.tool("submit_candidate", {"candidate_id": first})
    result = s.finish("completed", "submitted")
    assert result["evidence"]["selected_proposal_read_ids"] == [pdb, lookup]
    assert result["evidence"]["successful_reads"] == 2
    assert result["operations"]["cached_evaluations"] == 1
    assert result["operations"]["docking_evaluations"] == 2
    assert result["operations"]["constraint_checks"] == 3
    assert sum(result["tool_calls_by_name"].values()) == result["tool_calls"]
    decisions = [json.loads(line) for line in (s.output / "decisions.jsonl").read_text().splitlines()]
    proposal, = [r for r in decisions if r["stage"] == "proposal"]
    assert proposal["evidence"][1]["source_rows"] == [3]
    assert decisions[-1]["checks"]["check_candidate_assay"] == s.tool_calls - 1


def test_no_hits_are_visible_and_can_be_discounted(configured):
    configured.target.references = None
    path = configured.target.assays
    path.write_text(path.read_text().replace("CCOc1ccccc1", "CCCO"))
    e = Evidence(configured)
    query = e.search({"candidate_id": "c0000", "smiles": "CCOc1ccccc1"}, 5, 1.0)
    assert query["hits"] == []
    e.record(1, ASSAY_TOOL, query)
    assert e.citations("c0000", [1], "No comparable data")[0]["source_rows"] == []


def test_wrong_target_and_cross_split_identity_are_rejected(configured):
    configured.target.assay_target_id = "WRONG"
    with pytest.raises(ValueError, match="assay_target_id"):
        Evidence(configured)
    configured.target.assay_target_id = None
    configured.target.references = None
    configured.target.uniprot_id = "DIFFERENT"
    with pytest.raises(ValueError, match="UniProt"):
        Evidence(configured)
    configured.target.uniprot_id = "P12345"
    with configured.target.assays.open("a") as stream:
        stream.write("T,A,other_name,Ki,OCC,9999,test\n")
    with pytest.raises(ValueError, match="across"):
        Evidence(configured)


def test_off_ablation_never_reads_or_exposes_sources(configured, tmp_path):
    configured.codex.evidence_mode = "off"
    configured.target.assays.unlink()
    configured.target.references.unlink()
    s = MolecularSession(configured, tmp_path / "masked", "codex", 42, None, None)
    assert s.state()["evidence"]["reference_tools"] == []
    assert s.state()["evidence"]["assays"] is None
    assert not (s.output / "target_references.json").exists()
    assert not (s.output / "assay_evidence.json").exists()
    for name in (ASSAY_TOOL, "read_pdb_entry"):
        with pytest.raises(ValueError):
            s.tool(name, {})


def test_profile_and_directory_matching_do_not_mutate_task(task, tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(task.model_dump(mode="json")))
    before = sha256(path)
    refs = tmp_path / "refs"
    refs.mkdir()
    cmd = ["validate-task", str(path), "--profile", "agent", "--evidence-mode", "required",
           "--references-dir", str(refs)]
    with pytest.raises(ValueError, match="unavailable"):
        execute(parser().parse_args(cmd))
    snapshot(task, refs / "valid.json")
    result = execute(parser().parse_args(cmd))
    assert result["evidence"]["reference_tools"] == ["read_pdb_entry"]
    assert result["budget"]["max_docking_evaluations"] == 5
    assert result["max_tool_calls"] == 48 and sha256(path) == before
    snapshot(task, refs / "duplicate.json")
    with pytest.raises(ValueError, match="Multiple matching"):
        execute(parser().parse_args(cmd))
    task.target.receptor_pdbqt.write_text("different receptor")
    with pytest.raises(ValueError, match="unavailable"):
        execute(parser().parse_args(cmd))


def test_live_mcp_exposes_and_accepts_evidence(session):
    pytest.importorskip("mcp")
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from ligand_opt.mcp_tools import create_mcp, enabled_tools, serve_mcp

    async def exercise(address, token):
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, trust_env=False) as http:
            async with streamable_http_client(address, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    names = {t.name for t in (await client.list_tools()).tools}
                    assert names == set(enabled_tools(True, session.references, True))
                    assert names == {t.name for t in await create_mcp(session).list_tools()}
                    assert "read_uniprot_record" not in names
                    ids = []
                    for name in ("read_pdb_entry", ASSAY_TOOL):
                        reply = await client.call_tool(name, {})
                        assert not reply.isError
                        data = reply.structuredContent or json.loads(reply.content[0].text)
                        ids.append(data["evidence_id"])
                    assert not (await client.call_tool("inspect_ligand", {"candidate_id": "c0000"})).isError
                    assert not (await client.call_tool("edit_ligand", edit(ids=ids))).isError
    with serve_mcp(session) as (address, token):
        asyncio.run(exercise(address, token))
    assert session.records[-1]["evidence_ids"] == [1, 2]


def test_multiple_assays_do_not_imply_multiple_ligands(configured):
    with configured.target.assays.open("a") as stream:
        stream.write("T,B,match,IC50,CCOc1ccccc1,120,train\n")
    e = Evidence(configured)
    result = e.search({"candidate_id": "c0000", "smiles": "CCOc1ccccc1"}, 5, 0.9)
    assert result["unique_ligands"] == 1
    assert result["assay_endpoint_groups"] == result["hit_count"] == len(result["hits"]) == 2
    assert result["exact_parent_rows"] == [r["source_row"] for r in result["hits"]]
    neighbor = e.search({"candidate_id": "c0001", "smiles": "CCOc1ccc(F)cc1"}, 5, 0.4)
    assert neighbor["hit_count"] and neighbor["exact_parent_rows"] == []


def test_required_baseline_submission_needs_lookup_and_check(session):
    session.tool("check_candidate_assay", {"candidate_id": "initial"})
    with pytest.raises(ValueError, match="Read available evidence"):
        session.tool("submit_candidate", {"candidate_id": "initial"})
    session.tool("read_pdb_entry", {})
    session.tool("submit_candidate", {"candidate_id": "initial"})
    summary = session.finish("completed", "submitted")
    assert summary["evidence"]["uncited_read_ids"] == [3]
    assert summary["evidence"]["cited_read_ids"] == []


def test_benchmark_binds_snapshot_without_rewriting_original(task, tmp_path, monkeypatch):
    from ligand_opt import runner

    def baseline(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        file = directory / "best.sdf"
        file.write_text("fixture")
        return {"status": "ok", "score": -5, "pose_sdf": str(file)}

    monkeypatch.setattr(runner, "dock", baseline)
    monkeypatch.setattr(runner, "pocket_context", lambda _: {})
    task.budget.max_docking_evaluations = 1
    manifest = tmp_path / "input.yaml"
    manifest.write_text(yaml.safe_dump(task.model_dump(mode="json")))
    digest = sha256(manifest)
    folder = tmp_path / "snapshots"
    snapshot(task, folder / "binding.json")
    args = parser().parse_args(["benchmark", str(manifest), "--methods", "greedy",
                                "--references-dir", str(folder), "--output", str(tmp_path / "bench")])
    report = execute(args)
    assert sha256(manifest) == digest
    stats, = report["aggregates"]
    assert stats["runs_with_evidence_available"] == 1
    assert stats["runs_with_evidence_reads"] == stats["runs_with_cited_proposals"] == 0
    assert stats["total_tool_calls"] == 0 and stats["total_docking_evaluations"] == 1


def test_off_mode_hides_assays_from_sdk_allowlist(configured,tmp_path):
    pytest.importorskip("mcp")
    from ligand_opt.mcp_tools import create_mcp, enabled_tools

    configured.codex.evidence_mode = "off"
    e = Evidence(configured)
    assert ASSAY_TOOL not in enabled_tools(True, e.references, bool(e.assays))
    session=MolecularSession(configured,tmp_path/"off","codex",42,None,None)
    assert ASSAY_TOOL not in {t.name for t in asyncio.run(create_mcp(session).list_tools())}


def test_adaptive_registry_preserves_prepared_evidence_and_split(configured, tmp_path):
    from ligand_opt.experiment_tools import ExperimentTools, chemical_menu
    from ligand_opt.mcp_tools import create_mcp
    from ligand_opt.ternary_tools import TernaryTools

    session = MolecularSession(configured, tmp_path / "adaptive", "adaptive", 42, None, None)
    tools = ExperimentTools(session, chemical_menu(configured), {"recent": []},
                            [TernaryTools(tmp_path, {}, 0)])
    session.initialize(experiment=tools)
    registry = create_mcp(session)
    names = {t.name for t in asyncio.run(registry.list_tools())}
    assert {ASSAY_TOOL, "read_pdb_entry", "boltz2", "openfold3", "edit_ligand"} <= names
    assert "read_uniprot_record" in tools.unavailable
    assert "edit_ligand" not in tools.available()
    assay = session.tool(ASSAY_TOOL, {"choice": "c0000", "note": "compare"})
    assert assay["split"] == "train" and "heldout" not in json.dumps(assay)
    assert "edit_ligand" not in tools.available()
    session.tool("read_pdb_entry", {"choice": "target", "note": "source"})
    session.tool("edit_ligand", {"choice": tools.available()["edit_ligand"][0],
                                  "note": "Evidence concerns the parent only"})
    assert session.records[-1]["evidence_ids"] == [1, 2]
