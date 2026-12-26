"""Independent probes for the molecular MCP boundary and staged protocol."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ligand_opt import openai_api
from ligand_opt.chemistry import apply_edit, atom_table, canonical, molecule
from ligand_opt.codex_harness import run_codex
from ligand_opt.harness_stages import action_menu, search_tools
from ligand_opt.mcp_tools import create_mcp
from ligand_opt.models import Edit
from ligand_opt.session import MolecularSession

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

EDIT = {"operation": "attach", "atom_index": 0, "fragment_smiles": "[*]F", "rationale": "probe"}


def test_loopback_negative_cases_start_from_an_accepted_call(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_mcp_tools import invalid_arguments

    schema = {
        "type": "object",
        "properties": {"parent_id": {"type": "string"}, "edits": {"type": "array"}},
        "required": ["parent_id", "edits"],
        "additionalProperties": False,
    }
    good = {"parent_id": "c0000", "edits": [dict(EDIT), dict(EDIT, atom_index=2)]}
    bad = dict(invalid_arguments(schema, good))
    assert bad["extra"] == dict(good, _unknown=True)
    assert bad["missing/edits"] == {"parent_id": "c0000"}
    assert bad["type/edits"]["parent_id"] == good["parent_id"]
    assert bad["nested/atom_index"]["edits"] == [dict(EDIT, atom_index=True), good["edits"][1]]
    assert bad["nested/_unknown"]["edits"][0] == dict(EDIT, _unknown=True)
    assert good["edits"][0] == EDIT and "_unknown" not in good


def test_loopback_review_rejects_bad_calls_before_the_valid_turn(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_mcp_tools import review

    proof = review()
    assert proof["offline_fixture"] and proof["refused_unknown_tool"]
    assert proof["authentication_denials"] == 2
    assert proof["calls"] == proof["refused_extras"] == len(proof["probes"])
    for case in proof["probes"].values():
        assert case["accepted"] == 1 and case["state_unchanged"] and "extra" in case["refused"]
    assert "missing/evidence_ids" in proof["probes"]["submit_review"]["refused"]


@pytest.fixture
def session(task, tmp_path, monkeypatch):
    def score(smiles, task, folder, seed):
        return {"status": "ok", "score": -7.1, "contacts": {"distance_contacts": []}}

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-no-network")
    task.budget.max_docking_evaluations = 5
    s = MolecularSession(task, tmp_path / "case", "codex", 2026, score, lambda _: {})
    s.initialize()
    return s


@pytest.mark.parametrize(
    "name,args",
    [
        ("get_task_state", {"unknown": 123}),
        ("get_history", {"offset": -1}),
        ("get_history", {"offset": True}),
        ("get_history", {"limit": False}),
        ("get_history", {"limit": 0}),
        ("get_history", {"limit": 51}),
        ("get_history", {"limit": "3"}),
        ("edit_ligand", {"parent_id": "c0000", "edits": [dict(EDIT, atom_index=True)]}),
        ("edit_ligand", {"parent_id": "c0000", "edits": [dict(EDIT, atom_index="0")]}),
        ("edit_ligand", {"parent_id": "c0000", "edits": [dict(EDIT, rationale=" \t")]}),
        ("edit_ligand", {"parent_id": "c0000", "edits": [dict(EDIT, unknown="bad")]}),
        ("evaluate_candidate", {"candidate_id": True}),
        ("submit_candidate", {"candidate_id": "c0000"}),
        ("submit_candidate", {"candidate_id": "best", "unexpected": True}),
        ("shell", {}),
    ],
)
def test_schema_rejects_extra_fields_and_coercion(session, name, args):
    service = create_mcp(session)
    with pytest.raises(ToolError):
        asyncio.run(service.call_tool(name, args))
    assert session.steps == session.proposals == 0 and not session.submitted
    assert session.calls == 1


def test_malformed_parent_does_not_consume_batch(session):
    session.tool("edit_ligand", dict(parent_id="c0000", edits=[EDIT]))
    with pytest.raises(ValueError, match="evaluated"):
        session.tool("edit_ligand", dict(parent_id="c0001", edits=[EDIT]))
    assert session.proposals == session.steps == 1


def test_no_baseline_only_model_spend(session, monkeypatch):
    session.task.budget.max_docking_evaluations = 1
    monkeypatch.setattr(openai_api, "complete", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(openai_api.ModelError, match="no_edit_budget"):
        run_codex(session)
    assert session.api_usage["requests"] == 0


def test_pending_budget_includes_rejected_model_attempts(session):
    session.tool("edit_ligand", dict(parent_id="c0000", edits=[EDIT]))
    session.api_usage["attempted_tool_calls"] = session.task.codex.max_tool_calls - 3
    with pytest.raises(openai_api.ModelError, match="tool_call_budget"):
        search_tools(session)
    assert session.calls == 1 and session.submitted is None


def test_dry_run_removes_aliases_reversions_and_halogen_on_amine(session):
    session.initial["smiles"] = canonical("CN(C)c1ccccc1")
    session.seen = {session.initial["smiles"]: "c0000"}
    menu, stats = action_menu(session, session.initial)
    assert stats["duplicate"] > 0 and stats["new_hetero_halogen"] > 0
    assert sum(stats.values()) == 2 * stats["considered"]
    products = set()
    for (op, idx), fragments in menu.items():
        for f in fragments:
            s = apply_edit(
                session.initial["smiles"],
                Edit(operation=op, atom_index=idx, fragment_smiles=f, rationale="test"),
            )
            assert s not in products and s not in session.seen
            assert not any(
                {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"N", "F"}
                for b in molecule(s).GetBonds()
            )
            products.add(s)
    selected = sorted(products)[0]
    session.seen[selected] = "c0001"
    assert action_menu(session, session.initial)[1]["available"] == len(products) - 1
    assert session.tool_calls == session.steps == session.proposals == 0 and session.calls == 1


def test_compression_retains_parent_geometry_and_map_identity():
    rows = atom_table("CCO")
    geometry = [
        dict(
            ligand_atom_index=i,
            nearest_distance_angstrom=float(i + 2),
            protein_heavy_atoms_within_4A=i,
        )
        for i in reversed(range(3))
    ]
    edits = [
        dict(
            name="F@2",
            atom_index=1,
            operation="attach",
            fragment_smiles="[*]F",
            control=True,
            median_added_to_YY1_A=3.2,
            poses_passed=2,
        )
    ]
    result = dict(
        atom_table=rows, contacts=dict(ligand_atom_geometry=geometry), allowed_edits=edits
    )
    before = json.dumps(result)
    small = openai_api._compact("inspect_ligand", result)
    assert json.dumps(result) == before
    assert [r[-2:] for r in small["atom_table"]] == [[2.0, 0], [3.0, 1], [4.0, 2]]
    assert dict(zip(small["edit_columns"], small["allowed_edits"][0], strict=True)) == {
        **{k: v for k, v in edits[0].items() if k != "operation"},
        "site_1based": 2,
    }
    assert small["operation"] == "attach"


def reply(turn, tool, args, *, request_id=None, call_id=None):
    call = SimpleNamespace(
        id=call_id or f"call-{turn}",
        type="function",
        function=SimpleNamespace(name=tool, arguments=args),
    )
    return SimpleNamespace(
        id=request_id or f"reply-{turn}",
        model=openai_api.MODEL,
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))],
    )


@pytest.mark.parametrize("which", ["request_id", "call_id"])
def test_duplicate_wire_identity_stops_before_side_effects(session, monkeypatch, which):
    extra = {which: "duplicate"}
    responses = iter(
        [
            reply(1, "get_task_state", "{}", **extra),
            reply(2, "inspect_ligand", '{"candidate_id":"c0000"}', **extra),
        ]
    )
    monkeypatch.setattr(openai_api, "complete", lambda *a, **kw: next(responses))
    with pytest.raises(openai_api.ModelError, match="duplicate_tool_identity"):
        run_codex(session)
    assert session.tool_calls == 1 and not session.inspected
    turns = list(map(json.loads, (session.output / "model_turns.jsonl").read_text().splitlines()))
    assert turns[-1]["tool_index"] is None and turns[-1]["error"] == "duplicate_tool_identity"


@pytest.mark.parametrize(
    "raw",
    ['{"n":NaN}', '{"n":Infinity}', '{"n":1e999}', '{"n":0,"n":2}', "null", "[]", "{}invalid"],
)
def test_malformed_replies_never_reach_mcp(session, monkeypatch, raw):
    responses = iter([reply(i, "get_task_state", raw) for i in (1, 2)])
    monkeypatch.setattr(openai_api, "complete", lambda *a, **kw: next(responses))
    with pytest.raises(openai_api.ModelError, match="repeated_tool_error"):
        run_codex(session)
    assert session.api_usage["requests"] == 2 and session.tool_calls == 0


def test_action_menu_stops_undefined_ring_stereo_and_excess_mass(session):
    from rdkit.Chem.Descriptors import MolWt

    from ligand_opt.harness_stages import unassigned_stereo

    source = canonical("CC[NH+]1CCCCC1")
    session.initial_smiles = source
    session.task.constraints.scaffold_smiles = "C"
    session.initial["smiles"] = source
    session.seen = {source: "c0000"}
    session.initial["properties"]["mw"] = mw = MolWt(molecule(source))
    session.task.constraints.max_mw = mw + 18
    menu, stats = action_menu(session, session.initial)
    assert unassigned_stereo(molecule("CC[NH+]1CCC(O)CC1")) == 2
    assert stats["new_unspecified_stereo"] and stats["over_max_mw"]
    assert stats["available"] and sum(stats.values()) == 2 * stats["considered"]
    for (op, i), fragments in menu.items():
        for f in fragments:
            edit = Edit(operation=op, atom_index=i, fragment_smiles=f, rationale="check")
            mol = molecule(apply_edit(source, edit))
            assert not unassigned_stereo(mol) and MolWt(mol) <= mw + 18


@pytest.mark.parametrize("method", ["codex", "rsi"])
def test_mcp_writes_reject_retries_and_out_of_stage_submission(session, method):
    session.method = method
    session.task.budget.candidates_per_step = 2
    service = create_mcp(session)

    def call(name, **args):
        return asyncio.run(service.call_tool(name, args))

    def reject(name, **args):
        with pytest.raises(ToolError):
            call(name, **args)

    reject("submit_candidate", candidate_id="initial")
    reject("edit_ligand", parent_id="c0000", edits=[EDIT, dict(EDIT, rationale="renamed")])
    reject("edit_ligand", parent_id="c0000", edits=[EDIT, dict(EDIT, atom_index=999)])
    assert session.steps == session.proposals == 0
    call("get_task_state")
    call("inspect_ligand", candidate_id="c0000")
    call("edit_ligand", parent_id="c0000", edits=[EDIT])
    reject("edit_ligand", parent_id="best", edits=[dict(EDIT, rationale="again")])
    call("evaluate_candidate", candidate_id="c0001")
    reject("evaluate_candidate", candidate_id="c0001")
    assert session.steps == session.proposals == 1 and session.calls == 2
    assert not session.cached_evaluations
    reject("submit_candidate", candidate_id="c0000")
    # Even a prechecked leader must not bypass a remaining autonomous edit.
    session.checks["c0000"] = {"inspect_contact_evidence": 5, "check_candidate_assay": 6}
    reject("submit_candidate", candidate_id="c0000")
    assert not session.submitted
    session.task.budget.max_docking_evaluations = 2
    call("submit_candidate", candidate_id="c0000")
    assert session.submitted["candidate_id"] == "c0000"


@pytest.mark.parametrize(
    "name,value,reason",
    [
        ("max_logp", 0.0, "logp_outside_range"),
        ("min_qed", 0.95, "qed_below_minimum"),
        ("max_rotatable_bonds", 0, "too_many_rotatable_bonds"),
        ("min_similarity", 1.0, "similarity_below_minimum"),
    ],
)
def test_preflight_invalidated_by_changed_constraints(session, name, value, reason):
    from ligand_opt.chemistry import assess

    initial = action_menu(session, session.initial)
    old = getattr(session.task.constraints, name)
    setattr(session.task.constraints, name, value)
    menu, info = action_menu(session, session.initial)
    assert info[reason] > 0 and info.get("available", 0) < initial[1]["available"]
    for (op, i), frags in menu.items():
        for f in frags:
            product = apply_edit(
                session.initial_smiles,
                Edit(operation=op, atom_index=i, fragment_smiles=f, rationale="test"),
            )
            assert assess(product, session.initial_smiles, session.task.constraints)["feasible"]
    assert session.calls == 1 and session.steps == session.proposals == 0
    setattr(session.task.constraints, name, old)
    assert action_menu(session, session.initial) == initial


@pytest.mark.parametrize("method", ["codex", "rsi"])
def test_no_geometry_still_enforces_completion_and_fresh_checks(session, method):
    session.method = method
    session.initial["contacts"] = None
    service = create_mcp(session)

    def call(name, **args):
        return asyncio.run(service.call_tool(name, args))

    call("get_task_state")
    with pytest.raises(ToolError):
        call("edit_ligand", parent_id="c0000", edits=[EDIT])
    call("inspect_ligand", candidate_id="c0000")
    call("edit_ligand", parent_id="c0000", edits=[EDIT])
    other = dict(EDIT, fragment_smiles="[*]Cl")
    with pytest.raises(ToolError):
        call("edit_ligand", parent_id="c0000", edits=[other])
    assert session.proposals == session.steps == 1
    call("evaluate_candidate", candidate_id="c0001")
    call("check_candidate_assay", candidate_id="c0000")
    with pytest.raises(ToolError):
        call("submit_candidate", candidate_id="c0000")
    call("edit_ligand", parent_id="c0000", edits=[other])
    assert not session.checks
    call("evaluate_candidate", candidate_id="c0002")
    session.task.budget.max_docking_evaluations = 3
    with pytest.raises(ToolError):
        call("submit_candidate", candidate_id="c0000")
    assert "check_candidate_assay" in search_tools(session)
    call("check_candidate_assay", candidate_id="c0000")
    call("submit_candidate", candidate_id="c0000")
    assert session.submitted is session.initial


def test_checked_before_contacts_requires_fresh_assay(session):
    session.task.budget.max_docking_evaluations = 2
    session.tool("get_task_state", {})
    session.tool("inspect_ligand", {"candidate_id": "c0000"})
    session.tool("edit_ligand", dict(parent_id="c0000", edits=[EDIT]))
    session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    session.tool("check_candidate_assay", {"candidate_id": "c0000"})
    session.tool("inspect_contact_evidence", {"candidate_id": "c0000"})
    assert "check_candidate_assay" in search_tools(session)
    service = create_mcp(session)
    with pytest.raises(ToolError):
        asyncio.run(service.call_tool("submit_candidate", {"candidate_id": "c0000"}))
    session.tool("check_candidate_assay", {"candidate_id": "c0000"})
    assert "submit_candidate" in search_tools(session)


def test_empty_leader_menu_does_not_force_an_early_submission(session, monkeypatch):
    from ligand_opt import harness_stages

    session.tool("get_task_state", {})
    session.tool("inspect_ligand", {"candidate_id": "c0000"})
    session.tool("edit_ligand", dict(parent_id="c0000", edits=[EDIT]))
    session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    assert session.best is session.initial
    menu = harness_stages.action_menu

    def exclude_leader(context, row):
        if row is context.initial:
            return {}, {"available": 0}
        return menu(context, row)

    monkeypatch.setattr(harness_stages, "action_menu", exclude_leader)
    assert search_tools(session)["inspect_ligand"]["properties"]["candidate_id"]["enum"] == [
        "c0001"
    ]
    session.tool("inspect_ligand", {"candidate_id": "c0001"})
    choice = search_tools(session)["edit_ligand"]
    assert choice["properties"]["parent_id"]["enum"] == ["c0001"]
    assert session.best is session.initial
    log = list(map(json.loads, (session.output / "decisions.jsonl").read_text().splitlines()))
    assert log[-2]["stage"] == "fallback_parent" and log[-2]["leader"] == "c0000"
    before = len(log)
    monkeypatch.setattr(harness_stages, "action_menu", lambda *a: ({}, {"available": 0}))
    final = search_tools(session, record=False)
    assert final["inspect_contact_evidence"]["properties"]["candidate_id"]["enum"] == ["c0000"]
    assert len((session.output / "decisions.jsonl").read_text().splitlines()) == before
    session.tool("inspect_contact_evidence", {"candidate_id": "c0000"})
    session.tool("check_candidate_assay", {"candidate_id": "c0000"})
    assert "submit_candidate" in search_tools(session)
    monkeypatch.setattr(harness_stages, "action_menu", exclude_leader)
    with pytest.raises(ToolError):
        asyncio.run(create_mcp(session).call_tool("submit_candidate", {"candidate_id": "c0000"}))


@pytest.mark.parametrize("method", ["codex", "rsi"])
def test_concurrent_submit_closes_autonomous_ledger_exactly_once(session, method):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    session.method = method
    session.task.budget.max_docking_evaluations = 2
    server = create_mcp(session)

    def call(name, **params):
        return asyncio.run(server.call_tool(name, params))

    call("get_task_state")
    call("inspect_ligand", candidate_id="c0000")
    call("edit_ligand", parent_id="c0000", edits=[EDIT])
    call("evaluate_candidate", candidate_id="c0001")
    cid = session.best["candidate_id"]
    call("inspect_contact_evidence", candidate_id=cid)
    call("check_candidate_assay", candidate_id=cid)
    barrier = Barrier(2)

    def attempt(_):
        barrier.wait(timeout=10)
        try:
            call("submit_candidate", candidate_id=cid)
            return True
        except ToolError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt, range(2))) == 1
    assert session.closed and session.submitted is session.best
    assert session.tool_calls == 7 and not session.tool_errors
    frozen = (session.output / "tool_calls.jsonl").read_bytes()
    for name, params in [
        ("get_task_state", {}),
        ("check_candidate_assay", dict(candidate_id=cid)),
        ("submit_candidate", dict(candidate_id=cid)),
    ]:
        with pytest.raises(ToolError):
            call(name, **params)
    assert session.tool_calls == 7 and (session.output / "tool_calls.jsonl").read_bytes() == frozen
    assert len(frozen.splitlines()) == 7


def test_review_counter_stays_sealed_after_submission():
    from ligand_opt.review_agent import PURPOSES, ReviewTools

    title = next(iter(PURPOSES))
    tools = ReviewTools(SimpleNamespace(emit=lambda *a, **kw: "ok"), [], [(title,)], [])
    tools.findings.append(dict(evidence=2, decision=1))
    assert tools.submit([2]) == {"submitted": True}
    with pytest.raises(ValueError, match="closed"):
        tools.submit([2])
    assert tools.calls == 1


@pytest.mark.parametrize(
    "payload",
    [
        [],
        (),
        ("missing",),
        [SimpleNamespace(text="not json")],
        [SimpleNamespace(text='{"v":2,"v":3}')],
        dict(score=float("nan")),
        dict(score="\ud800"),
        dict(atom_table=[{}]),
    ],
)
def test_tool_response_protocol_error_is_terminal_and_sanitized(payload):
    class InvalidResult:
        async def call_tool(self, name, params):
            return payload

    with pytest.raises(openai_api.ModelError, match="invalid_tool_response"):
        openai_api._invoke(InvalidResult(), "inspect_ligand", {}, None)


@pytest.mark.parametrize(
    "tool,result",
    [
        ("evaluate_candidate", {"candidate_id": "c0000", "status": "ok", "score": -7}),
        (
            "evaluate_candidate",
            {"status": "failed", "error": "bad worker", "candidate_id": "c0002"},
        ),
        ("inspect_ligand", {"candidate_id": "c0000"}),
        ("inspect_contact_evidence", {"candidate_id": "c0002", "status": "ok"}),
        ("check_candidate_assay", {"candidate_id": "c0002", "status": "ok"}),
        ("submit_candidate", {"submitted": {"candidate_id": "c0000"}}),
        ("submit_candidate", {"submitted": True}),
    ],
)
def test_wrong_candidate_in_reply_is_a_protocol_failure(tool, result):
    class Mismatch:
        async def call_tool(self, name, params):
            return result

    with pytest.raises(openai_api.ModelError, match="invalid_tool_response"):
        openai_api._invoke(Mismatch(), tool, {"candidate_id": "c0001"}, None)


def test_missing_ack_after_commit_must_not_retry_or_claim_a_clean_submission(monkeypatch):
    class UncertainSubmission:
        committed = False

        async def list_tools(self):
            return [
                SimpleNamespace(
                    name="submit_candidate", description="", inputSchema={"type": "object"}
                )
            ]

        async def call_tool(self, name, params):
            assert not self.committed
            self.committed = True
            raise ToolError("response serialization failed")

    service = UncertainSubmission()
    seen = []
    usage = {}
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-no-network")
    monkeypatch.setattr(
        openai_api,
        "complete",
        lambda *a, **k: reply(1, "submit_candidate", '{"candidate_id":"c0000"}'),
    )
    with pytest.raises(openai_api.ModelError, match="invalid_tool_response"):
        openai_api.agent(
            service,
            "",
            "",
            submitted=lambda: service.committed,
            usage=usage,
            budget=3,
            timeout=20,
            trace=seen.append,
        )
    assert usage["requests"] == 1 and service.committed
    assert len(seen) == 1 and seen[0]["status"] == "failed"
    assert seen[0]["error"] == "invalid_tool_response" and "serialization" not in str(seen)
