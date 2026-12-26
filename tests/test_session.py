import concurrent.futures
import json

import pytest

from ligand_opt import runner
from ligand_opt.models import Edit
from ligand_opt.session import MolecularSession


@pytest.fixture
def session(task, tmp_path):
    def dock(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        pose = directory / "best.sdf"
        pose.write_text("Mock only, for state-machine tests")
        return {"status": "ok", "score": -len(smiles), "pose_sdf": str(pose)}

    result = MolecularSession(task, tmp_path / "run", "codex", 42, dock, lambda task: {})
    result.initialize()
    return result


def edit_args(index=0, fragment="[*]F"):
    return {"parent_id": "c0000", "edits": [{
        "operation": "attach", "atom_index": index, "fragment_smiles": fragment,
        "rationale": "state-machine test",
    }]}


def test_agent_must_evaluate_before_submission_and_cannot_edit_after(session):
    result = session.tool("edit_ligand", edit_args())
    candidate = result["candidates"][0]
    assert candidate["status"] == "pending"
    assert session.calls == 1
    with pytest.raises(ValueError, match="evaluated"):
        session.tool("submit_candidate", {"candidate_id": candidate["candidate_id"]})
    session.tool("evaluate_candidate", {"candidate_id": candidate["candidate_id"]})
    session.tool("submit_candidate", {"candidate_id": candidate["candidate_id"]})
    with pytest.raises(ValueError, match="closed"):
        session.tool("edit_ligand", edit_args())
    summary = session.finish("completed", "submitted")
    assert summary["computational_success"]
    assert summary["selected_candidate_id"] == candidate["candidate_id"]


def test_no_submission_is_not_silently_replaced_by_best_candidate(session):
    result = session.tool("edit_ligand", edit_args())
    session.tool("evaluate_candidate", {"candidate_id": result["candidates"][0]["candidate_id"]})
    summary = session.finish("failed", "missing_submission")
    assert summary["best_observed_candidate_id"] == "c0001"
    assert summary["best_smiles"] is None
    assert not summary["computational_success"]


def test_cached_and_concurrent_evaluations_use_only_one_budget_slot(session):
    result = session.tool("edit_ligand", edit_args())
    candidate_id = result["candidates"][0]["candidate_id"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: session.evaluate(candidate_id), range(8)))
    assert all(r["status"] == "ok" for r in results)
    assert session.calls == 2
    with pytest.raises(ValueError, match="docking_budget"):
        session.tool("edit_ligand", edit_args())


def test_invalid_edits_and_duplicates_are_counted(session):
    session.task.codex.failure_credit = False  # Legacy mode allows a queue larger than docking budget.
    result = session.tool("edit_ligand", edit_args(999))
    assert result["candidates"][0]["status"] == "invalid_edit"
    session.tool("edit_ligand", edit_args())
    result = session.tool("edit_ligand", edit_args())
    assert result["candidates"][0]["status"] == "duplicate"
    assert session.proposals == 3
    assert session.calls == 1
    with pytest.raises(ValueError, match="step_budget"):
        session.tool("edit_ligand", edit_args())


def test_constraints_are_checked_on_server_before_docking(session):
    session.task.constraints.max_mw = 1
    result = session.tool("edit_ligand", edit_args())
    assert result["candidates"][0]["status"] == "constraint_failed"
    session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert session.calls == 1


def test_tool_budget_includes_invalid_candidate_requests(session):
    session.task.codex.max_tool_calls = 4
    for _ in range(4):
        with pytest.raises(ValueError, match="Unknown candidate"):
            session.tool("evaluate_candidate", {"candidate_id": "fabricated"})
    with pytest.raises(ValueError, match="tool_call_budget"):
        session.tool("get_task_state", {})
    assert len((session.output / "tool_calls.jsonl").read_text().splitlines()) == 4


def test_proposal_budget_is_enforced_inside_batch(session):
    session.task.budget.candidates_per_step = 3
    session.task.budget.max_proposals = 1
    args = edit_args()
    args["edits"] *= 3
    result = session.tool("edit_ligand", args)
    assert len(result["candidates"]) == session.proposals == 1
    assert session.tool("evaluate_candidate", {"candidate_id": "c0001"})["status"] == "ok"


def test_docking_exception_is_counted_and_cannot_be_retried_for_free(session):
    session.tool("edit_ligand", edit_args())

    def fail(*args):
        raise RuntimeError("worker failure")

    session.dock = fail
    first = session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    second = session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert first["status"] == second["status"] == "failed"
    assert session.calls == 2


def test_codex_runner_requires_submission(task, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import ligand_opt.codex_harness

    def initialize(self):
        pass

    monkeypatch.setattr(MolecularSession, "initialize", initialize)
    monkeypatch.setattr(ligand_opt.codex_harness, "run_codex", lambda *args: None)
    summary = runner.run_task(task, tmp_path / "codex", "codex")
    assert summary["status"] == "failed"
    assert "without submitting" in summary["error"]["message"]


def test_mcp_http_exposes_only_domain_tools_and_enforces_auth(session):
    import asyncio

    pytest.importorskip("mcp")
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from ligand_opt.mcp_tools import enabled_tools, serve_mcp

    async def exercise(address, token):
        async with httpx.AsyncClient() as unauthenticated:
            response = await unauthenticated.post(address, json={})
            assert response.status_code == 401
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as http:
            async with streamable_http_client(address, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as client:
                    await client.initialize()
                    advertised = {t.name for t in (await client.list_tools()).tools}
                    assert advertised == set(enabled_tools(True, session.references))
                    response = await client.call_tool("get_task_state", {})
                    assert not response.isError
                    response = await client.call_tool("inspect_ligand", {"candidate_id": "c0000"})
                    assert not response.isError
                    response = await client.call_tool("edit_ligand", edit_args())
                    assert not response.isError
                    response = await client.call_tool("submit_candidate", {"candidate_id": "c0001"})
                    assert response.isError
                    response = await client.call_tool("evaluate_candidate", {"candidate_id": "c0001"})
                    assert not response.isError
                    response = await client.call_tool("submit_candidate", {"candidate_id": "c0001"})
                    assert response.isError  # No geometry still requires an assay check.
                    response = await client.call_tool("check_candidate_assay", {"candidate_id": "c0001"})
                    assert not response.isError
                    response = await client.call_tool("submit_candidate", {"candidate_id": "c0001"})
                    assert not response.isError

    with serve_mcp(session) as (address, token):
        asyncio.run(exercise(address, token))
    assert session.submitted["candidate_id"] == "c0001"
    events = [json.loads(line) for line in (session.output / "tool_calls.jsonl").read_text().splitlines()]
    assert len(events) == 7


def test_agent_cannot_use_out_of_vocabulary_fragment(session):
    result = session.tool("edit_ligand", edit_args(fragment="[*]CCCCCC"))
    assert result["candidates"][0]["status"] == "invalid_edit"
    assert session.proposals == 1
    assert session.calls == 1


def test_scaffold_removal_fails_before_docking(session):
    # A valid aromatic C -> N edit changes the required benzene scaffold.
    index = next(a["index"] for a in session.tool(
        "inspect_ligand", {"candidate_id": "c0000"}
    )["atom_table"] if a["aromatic"] and a["hydrogens"])
    edit = Edit(operation="replace_atom", atom_index=index, fragment_smiles="N", rationale="test")
    result = session.tool("edit_ligand", {"parent_id": "c0000", "edits": [edit.model_dump()]})
    candidate = result["candidates"][0]
    assert candidate["status"] == "constraint_failed"
    assert "scaffold_missing" in candidate["violations"]
    assert session.calls == 1


def test_failure_credit_is_evidence_bound_and_cached(session):
    result = session.tool('edit_ligand', edit_args(999))
    assert result['state']['failure_credit']['counts'] == {'invalid_edit': 1}
    report = session.tool('review_failures', {})
    assert report['events'][0]['evidence']['candidate_id'] == 'c0001'
    assert report['events'][0]['stage'] == 'editing'
    assert session.calls == 1
    assert session.proposals == 1
    assert session.tool('review_failures', {})['event_count'] == 1
    saved = json.loads((session.output / 'failure_credit.json').read_text())
    assert saved['event_count'] == 1


def test_inspection_marks_scaffold_without_banning_attachments(session):
    result = session.tool('inspect_ligand', {'candidate_id': 'c0000'})
    assert len(result['scaffold_atom_indices']) == 6
    assert all(result['atom_table'][i]['aromatic'] for i in result['scaffold_atom_indices'])
    assert result['remaining']['docking_evaluations'] == 1


def test_failure_credit_disabled_preserves_baseline_observations(session):
    session.task.codex.failure_credit = False
    result = session.tool('edit_ligand', edit_args(999))
    assert 'failure_credit' not in result['state']
    with pytest.raises(ValueError, match='disabled'):
        session.tool('review_failures', {})


def test_final_failure_report_preserves_no_submission(session):
    summary = session.finish('failed', 'missing_submission')
    report = json.loads((session.output / 'failure_credit.json').read_text())
    assert report['counts']['unsubmitted'] == 1
    assert not summary['computational_success']
    assert summary['failure_credit']['event_count'] == 2


def test_failure_harness_caps_pending_queue_to_docking_slots(session):
    session.task.budget.candidates_per_step = 2
    args = edit_args()
    args['edits'].append(edit_args(fragment='[*]Cl')['edits'][0])
    result = session.tool('edit_ligand', args)
    assert len(result['candidates']) == 1
    assert result['unattempted_edits'] == 1
    assert session.proposals == 1
    with pytest.raises(ValueError, match='pending'):
        session.tool('edit_ligand', edit_args())
    assert session.steps == 1


def test_failure_harness_rejects_worse_submission_without_substitution(session):
    session.tool('edit_ligand', edit_args())
    session.tool('evaluate_candidate', {'candidate_id': 'c0001'})
    with pytest.raises(ValueError, match='c0001'):
        session.tool('submit_candidate', {'candidate_id': 'c0000'})
    assert session.submitted is None
    assert not session.closed
    session.tool('submit_candidate', {'candidate_id': 'c0001'})
    assert session.submitted['candidate_id'] == 'c0001'


def test_compact_state_keeps_geometry_in_inspection(session):
    session.initial['contacts'] = {'some_atom_contacts': [1, 2, 3]}
    state = session.tool('get_task_state', {})
    assert 'contacts' not in state['initial']
    assert 'contacts' not in state['best']
    assert session.tool('inspect_ligand', {'candidate_id': 'c0000'})['contacts']


def test_explicit_candidate_aliases_resolve_to_actual_records(session):
    assert session.tool('inspect_ligand', {'candidate_id': 'initial'})['candidate_id'] == 'c0000'
    session.tool('edit_ligand', edit_args())
    session.tool('evaluate_candidate', {'candidate_id': 'c0001'})
    assert session.tool('inspect_ligand', {'candidate_id': 'best'})['candidate_id'] == 'c0001'
    assert session.candidate('initial')['candidate_id'] == 'c0000'
    with pytest.raises(ValueError, match='Unknown candidate'):
        session.candidate('invented')
