"""OpenAI transport tests. HTTP is intercepted below the real OpenAI SDK."""

import json
from types import SimpleNamespace

import httpx
import pytest

from ligand_opt import codex_harness, openai_api
from ligand_opt.session import MolecularSession

pytest.importorskip("mcp")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(openai_api, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-credential")
    monkeypatch.setenv("OPENAI_MODEL", "old-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "old-test-only")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    # No accidental network if a test forgets to set its response.
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda *args: pytest.fail("no HTTP expected")
    )


@pytest.fixture
def harness(task, tmp_path):
    def dock(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        pose = directory / "best.sdf"
        pose.write_text("test")
        return {"status": "ok", "score": -6 - int(directory.name[1:]), "pose_sdf": str(pose)}

    session = MolecularSession(task, tmp_path / "session", "codex", 2026, dock, lambda _: {})
    session.initialize()
    return session


def mock_service(monkeypatch, calls, *, model="gpt-5.4-nano-2026-03-17", status=200):
    sent = []

    def handle(self, request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-openai-credential"
        assert "api-key" not in request.headers
        assert "old-test-only" not in str(dict(request.headers))
        body = json.loads(request.content)
        assert body["model"] == "gpt-5.4-nano"
        assert body["max_completion_tokens"] > 0
        sent.append(body)
        if status != 200:
            return httpx.Response(
                status, json={"error": {"message": "private echo test-openai-credential"}}
            )
        msg = {"role": "assistant", "content": "OK"}
        finish = "stop"
        if calls:
            name, args = calls.pop(0)
            msg.update(
                content=None,
                tool_calls=[
                    dict(
                        id=f"call{len(sent)}",
                        type="function",
                        function=dict(name=name, arguments=json.dumps(args)),
                    )
                ],
            )
            finish = "tool_calls"
        return httpx.Response(
            status,
            json=dict(
                id=f"chat-{len(sent)}",
                model=model,
                object="chat.completion",
                created=1,
                choices=[dict(index=0, finish_reason=finish, message=msg)],
                usage=dict(prompt_tokens=3, completion_tokens=1, total_tokens=4),
            ),
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return sent


def test_only_openai_credential_and_read_new_value(monkeypatch, harness):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(openai_api.ModelError, match="api_key_missing"):
        codex_harness.run_codex(harness)
    assert harness.tool_calls == 0
    openai_api.ENV_FILE.write_text("OPENAI_API_KEY=test-openai-credential\n")
    sent = mock_service(monkeypatch, [])
    assert codex_harness.check_local_codex()["provider"] == "openai"
    assert len(sent) == 1


def test_environment_precedes_dotenv_and_ignores_legacy_settings(monkeypatch):
    openai_api.ENV_FILE.write_text("OPENAI_API_KEY=old-test-only\n")
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "old-test-only")
    sent = mock_service(monkeypatch, [])
    assert openai_api.check()["resolved_model"] == "gpt-5.4-nano-2026-03-17"
    assert len(sent) == 1


def test_no_redirects_with_credentials(monkeypatch):
    requests = []

    def redirect(self, request):
        requests.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://example.invalid/new"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", redirect)
    with pytest.raises(openai_api.ModelError, match="api_unavailable"):
        openai_api.check()
    assert requests == ["https://api.openai.com/v1/chat/completions"]


@pytest.mark.parametrize("model", ["other", "gpt-5x4-nano", "gpt-5.4-nano-preview"])
def test_refuse_other_model_or_rerouting(harness, monkeypatch, model):
    with pytest.raises(openai_api.ModelError, match="Only OpenAI"):
        codex_harness.run_codex(harness, model)
    calls = mock_service(monkeypatch, [("get_task_state", {})], model=model)
    with pytest.raises(openai_api.ModelError, match="codex_model_changed"):
        codex_harness.run_codex(harness)
    assert len(calls) == 1 and harness.tool_calls == 0


def test_molecular_calls_and_usage(harness, monkeypatch):
    steps = [
        ("get_task_state", {}),
        ("inspect_ligand", {"candidate_id": "c0000"}),
        (
            "edit_ligand",
            dict(
                parent_id="c0000",
                edits=[
                    dict(
                        operation="attach",
                        atom_index=0,
                        fragment_smiles="[*]F",
                        rationale="fixture",
                    )
                ],
            ),
        ),
        ("evaluate_candidate", dict(candidate_id="c0001")),
        ("check_candidate_assay", dict(candidate_id="c0001")),
        ("submit_candidate", dict(candidate_id="c0001")),
    ]
    sent = mock_service(monkeypatch, steps)
    codex_harness.run_codex(harness)
    assert harness.submitted["candidate_id"] == "c0001"
    assert len(sent) == harness.tool_calls == 6
    assert json.loads(sent[3]["messages"][-1]["content"])["candidates"][0]["status"] == "pending"
    assert json.loads(sent[4]["messages"][-1]["content"])["status"] == "ok"
    assert harness.api_usage["input_tokens"] == 18
    assert all(not s["parallel_tool_calls"] for s in sent)
    assert all("shell" not in t["function"]["name"] for t in sent[0]["tools"])
    metadata = json.loads((harness.output / "codex_metadata.json").read_text())
    assert metadata["provider"] == "openai" and metadata["model"] == "gpt-5.4-nano"
    assert all(
        b"test-openai-credential" not in p.read_bytes() for p in harness.output.rglob("*.json*")
    )


def test_staged_tools_are_refreshed_and_enforced(harness, monkeypatch):
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {}),
            ("submit_candidate", {"candidate_id": "initial"}),
        ],
    )
    schema = {"type": "object", "properties": {}, "additionalProperties": False, "required": []}
    stages = iter([{"get_task_state": schema}, {"inspect_ligand": schema, "unknown_tool": schema}])
    with pytest.raises(openai_api.ModelError, match="unregistered_tool"):
        codex_harness.run_codex(harness, tool_schemas=lambda: next(stages))
    assert [[t["function"]["name"] for t in r["tools"]] for r in sent] == [
        ["get_task_state"],
        ["inspect_ligand"],
    ]
    assert all(r["tools"][0]["function"]["strict"] for r in sent)
    assert harness.submitted is None and harness.tool_calls == 1


def test_staged_repeated_rejections_stop_metered_retries(harness, monkeypatch):
    sent = mock_service(monkeypatch, [("edit_ligand", {})] * 3)
    with pytest.raises(openai_api.ModelError, match="repeated_tool_error"):
        codex_harness.run_codex(harness, tool_schemas=lambda: {"edit_ligand": {}})
    assert len(sent) == 2
    assert harness.submitted is None


def test_timeout_before_using_late_response(harness, monkeypatch):
    mock_service(monkeypatch, [("get_task_state", {})])
    times = iter([0, 0, 3])
    monkeypatch.setattr(openai_api, "time", SimpleNamespace(monotonic=lambda: next(times)))
    harness.task.codex.timeout_seconds = 2
    with pytest.raises(openai_api.ModelError, match="codex_timeout"):
        codex_harness.run_codex(harness)
    assert harness.tool_calls == 0


def test_invalid_calls_count_against_budget(harness, monkeypatch):
    harness.task.codex.max_tool_calls = 4
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {"extra": 1}),
            ("get_task_state", {}),
            ("get_task_state", {"extra": 2}),
            ("get_task_state", {}),
            ("get_task_state", {}),
        ],
    )
    with pytest.raises(openai_api.ModelError, match="tool_call_budget"):
        codex_harness.run_codex(
            harness,
            tool_schemas=lambda: {
                "get_task_state": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                }
            },
        )
    assert len(sent) == 4 and harness.tool_calls == 2
    assert harness.api_usage["rejected_calls"] == 2
    assert json.loads((harness.output / "codex_run.json").read_text())["attempted_tool_calls"] == 4


@pytest.mark.parametrize(
    "calls,reason", [([], "codex_no_submission"), ([("shell", {})], "unregistered_tool")]
)
def test_only_submission_is_success(harness, monkeypatch, calls, reason):
    mock_service(monkeypatch, calls)
    with pytest.raises(openai_api.ModelError, match=reason):
        codex_harness.run_codex(harness)
    assert harness.submitted is None


@pytest.mark.parametrize(
    "status,code", [(401, "api_access_denied"), (429, "api_limit"), (404, "api_model_unavailable")]
)
def test_errors_are_sanitized_and_no_retry(harness, monkeypatch, status, code):
    sent = mock_service(monkeypatch, [], status=status)
    with pytest.raises(openai_api.ModelError, match=code):
        codex_harness.run_codex(harness)
    assert len(sent) == 1
    assert "private echo" not in (harness.output / "codex_run.json").read_text()


def test_stage_guards_baseline_and_logs_protocol_failure(harness, monkeypatch):
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {}),
            ("inspect_ligand", {"candidate_id": "c0000"}),
            ("submit_candidate", {"candidate_id": "c0000"}),
        ],
    )
    with pytest.raises(openai_api.ModelError, match="unregistered_tool"):
        codex_harness.run_codex(harness)
    assert [t["function"]["name"] for t in sent[-1]["tools"]] == ["edit_ligand"]
    assert harness.submitted is None
    turns = list(map(json.loads, (harness.output / "model_turns.jsonl").read_text().splitlines()))
    assert [r["tool_index"] for r in turns] == [1, 2, None]
    assert turns[-1]["status"] == "failed" and turns[-1]["error"] == "unregistered_tool"


def test_reordered_duplicate_edits_do_not_consume_proposals(harness, monkeypatch):
    harness.task.budget.candidates_per_step = 2
    harness.task.budget.max_docking_evaluations = 3
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="x")
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {}),
            ("inspect_ligand", {"candidate_id": "c0000"}),
            ("edit_ligand", {"parent_id": "c0000", "edits": [edit, dict(edit, rationale="y")]}),
            ("edit_ligand", {"edits": [dict(edit, rationale="z"), edit], "parent_id": "c0000"}),
        ],
    )
    with pytest.raises(openai_api.ModelError, match="repeated_tool_error"):
        codex_harness.run_codex(harness)
    assert len(sent) == 4 and harness.proposals == harness.steps == 0
    assert harness.api_usage["rejected_calls"] == 2


def test_impossible_constraints_stop_before_any_paid_turn(harness, monkeypatch):
    harness.task.constraints.max_mw = 1
    sent = mock_service(monkeypatch, [])
    with pytest.raises(openai_api.ModelError, match="no_feasible_edit"):
        codex_harness.run_codex(harness)
    assert not sent and not harness.api_usage["requests"]
    assert not harness.proposals and harness.submitted is None and harness.calls == 1


def test_no_evaluated_edit_is_not_a_successful_search(harness, monkeypatch):
    harness.dock = lambda *args: {"status": "failed", "error": "fixture failure"}
    harness.task.budget.max_steps = 1
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="x")
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {}),
            ("inspect_ligand", {"candidate_id": "c0000"}),
            ("edit_ligand", {"parent_id": "c0000", "edits": [edit]}),
            ("evaluate_candidate", {"candidate_id": "c0001"}),
        ],
    )
    with pytest.raises(openai_api.ModelError, match="no_evaluated_edit"):
        codex_harness.run_codex(harness)
    assert len(sent) == 4 and harness.submitted is None and harness.calls == 2


def test_molecular_evidence_required_for_every_parent(harness, monkeypatch):
    harness.task.budget.max_docking_evaluations = 3
    harness.evidence.mode = "required"
    harness.evidence.assays = {"target_id": "target", "source_sha256": "frozen", "rows": []}
    harness.evidence.tools = ["read_pdb_entry"]
    harness.references.update(retrieved_at="fixture", sources={"pdb": {"status": "ok", "data": {}}})
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="fixture")
    first = dict(parent_id="c0000", edits=[edit], evidence_ids=[3, 4], evidence_note="No hits")
    second = dict(
        parent_id="c0001",
        edits=[dict(edit, atom_index=1)],
        evidence_ids=[3, 8],
        evidence_note="No hits",
    )
    # A missing or duplicated citation and an assay for a stale parent cost a turn,
    # but never reach the candidate ledger. A valid response can still recover.
    actions = [
        ("get_task_state", {}),
        ("inspect_ligand", {"candidate_id": "c0000"}),
        ("read_pdb_entry", {}),
        ("search_assay_evidence", {"candidate_id": "c0000"}),
        ("edit_ligand", dict(first, evidence_ids=[4])),
        ("edit_ligand", dict(first, evidence_ids=[4, 4])),
        ("edit_ligand", first),
        ("evaluate_candidate", {"candidate_id": "c0001"}),
        ("inspect_ligand", {"candidate_id": "c0001"}),
        ("search_assay_evidence", {"candidate_id": "c0001"}),
        ("edit_ligand", dict(second, evidence_ids=[3, 4])),
        ("edit_ligand", second),
        ("evaluate_candidate", {"candidate_id": "c0002"}),
        ("check_candidate_assay", {"candidate_id": "c0002"}),
        ("submit_candidate", {"candidate_id": "c0002"}),
    ]
    sent = mock_service(monkeypatch, actions)
    codex_harness.run_codex(harness)
    assert harness.submitted["candidate_id"] == "c0002"
    assert [r["evidence_ids"] for r in harness.records[1:]] == [[3, 4], [3, 8]]
    assert len(sent) == 15 and harness.tool_calls == 12
    assert harness.api_usage["rejected_calls"] == 3
    assert harness.steps == 2 and harness.cached_evaluations == 0
    assert all(req["tools"][0]["function"]["strict"] for req in sent)
    assert not any(
        t["function"]["name"] == "submit_candidate" for req in sent[:-1] for t in req["tools"]
    )


@pytest.mark.parametrize("advice", [False, True])
def test_reviewed_bundle_and_integrity(task, tmp_path, monkeypatch, advice):
    from rdkit import Chem

    from ligand_opt import molecular_report, runner, workflow_replay
    from ligand_opt.edit_policy import make_policy
    from ligand_opt.harness_history import harness_history
    from ligand_opt.molecular_audit import audit_search
    from ligand_opt.utils import write_json

    def fake_dock(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        request = dict(task=task.model_dump(mode="json"), smiles=smiles, seed=seed + 1)
        write_json(directory / "request.json", request)
        pose = directory / "best.sdf"
        with Chem.SDWriter(str(pose)) as writer:
            writer.write(Chem.MolFromSmiles(smiles))
        delta = (1 if seed == 2026 else -1) * int(directory.name[1:])
        result = dict(status="ok", score=-7 - delta, scoring_function="vina", pose_sdf=str(pose))
        if advice:
            result["contacts"] = dict(
                ligand_atom_geometry=[
                    dict(
                        ligand_atom_index=a.GetIdx(),
                        element=a.GetSymbol(),
                        nearest_distance_angstrom=4.3,
                        protein_heavy_atoms_within_4A=2,
                    )
                    for a in Chem.MolFromSmiles(smiles).GetAtoms()
                ]
            )
        write_json(directory / "docking.json", result)
        return result

    monkeypatch.setattr(runner, "dock", fake_dock)
    monkeypatch.setattr(workflow_replay, "dock", fake_dock)
    monkeypatch.setattr(runner, "pocket_context", lambda _: {})
    monkeypatch.setattr(
        molecular_report, "_pdf", lambda folder: (folder / "report.pdf").write_bytes(b"fixture")
    )
    folder = tmp_path / "runs" / "search"
    task.target.name = "test </script><script>untrusted()</script>"
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="fixture")
    sent = mock_service(
        monkeypatch,
        [
            ("get_task_state", {}),
            ("inspect_ligand", {"candidate_id": "c0000"}),
            ("edit_ligand", dict(parent_id="c0000", edits=[edit])),
            ("evaluate_candidate", {"candidate_id": "c0001"}),
            ("check_candidate_assay", {"candidate_id": "c0001"}),
            ("submit_candidate", {"candidate_id": "c0001"}),
        ],
    )
    source = tmp_path / "weights.json" if advice else None
    if advice:
        write_json(source, make_policy("b" * 64))
    result = runner.run_task(task, folder, "codex", review=True, edit_policy=source)
    assert (
        result["computational_success"]
        and not result["review"]["assay"]["passes_computational_assay"]
    )
    bundle = folder / "report"
    outcome = molecular_report.export_bundle(folder, bundle)
    assert outcome["audit"]["verified_model_turns"] == len(sent) == 6
    assert "<script>untrusted()" not in (bundle / "report.html").read_text()
    assert len(Chem.SDMolSupplier(str(bundle / "candidates.sdf"))) == 2
    assert len(Chem.SDMolSupplier(str(bundle / "review.sdf"))) == 2
    with pytest.raises(ValueError, match="new report"):
        molecular_report.export_bundle(folder, bundle)
    roots = [folder.parent]
    key = harness_history(roots)[0]["id"]
    if advice:
        info = outcome["audit"]["advice"]
        assert info["batches"] == info["offers"] == len(info["edits"]) == 1
        assert info["edits"][0]["candidate"] == "c0001"
        assert "advice.csv" in harness_history(roots, key)["downloads"]
        notes = folder / "decisions.jsonl"
        original_notes = notes.read_text()
        for kind in ("missing", "changed", "position"):
            events = list(map(json.loads, original_notes.splitlines()))
            (entry,) = [r for r in events if r["stage"] == "edit_advice"]
            if kind == "missing":
                events.remove(entry)
            elif kind == "changed":
                entry["suggestions"][0]["rank_score"] += 1
            else:
                entry["next_turn"] += 1
            notes.write_text("".join(json.dumps(e) + "\n" for e in events))
            with pytest.raises(ValueError):
                audit_search(folder)
            assert not harness_history(roots, key)["downloads"]
        notes.write_text(original_notes)
        turns = folder / "model_turns.jsonl"
        saved_turns = turns.read_text()
        events = list(map(json.loads, saved_turns.splitlines()))
        events[2]["schemas_sha256"]["edit_ligand"] = "0" * 64
        turns.write_text("".join(json.dumps(e) + "\n" for e in events))
        with pytest.raises(ValueError, match="offered schema"):
            audit_search(folder)
        turns.write_text(saved_turns)
    assert "report.pdf" in harness_history(roots, key)["downloads"]
    assert harness_history(roots, key, "report.pdf") == b"fixture"
    assert harness_history(roots, key, "tool_calls.jsonl") is None
    (bundle / "report.pdf").write_bytes(b"changed")
    assert harness_history(roots, key, "report.pdf") is None
    (bundle / "report.pdf").unlink()
    (bundle / "report.pdf").symlink_to(folder / "codex_run.json")
    assert harness_history(roots, key, "report.pdf") is None
    source = folder / "source_snapshot" / "session.py"
    saved = source.read_bytes()
    source.write_bytes(saved + b"\n")
    with pytest.raises(ValueError, match="Saved source code"):
        audit_search(folder)
    source.write_bytes(saved)
    turns = folder / "model_turns.jsonl"
    original = turns.read_text()
    turns.write_text(original.replace('"tool_index": 2', '"tool_index": 1'))
    with pytest.raises(ValueError, match="Model turns"):
        audit_search(folder)
    corrupt = list(map(json.loads, original.splitlines()))
    corrupt[2]["mcp_arguments_sha256"] = "0" * 64
    turns.write_text("".join(json.dumps(r) + "\n" for r in corrupt))
    with pytest.raises(ValueError, match="Model turns"):
        audit_search(folder)
    turns.write_text(original)
    path = folder / "tool_calls.jsonl"
    log = list(map(json.loads, path.read_text().splitlines()))
    log[2]["arguments"]["edits"][0]["atom_index"] = 3
    path.write_text("".join(json.dumps(r) + "\n" for r in log))
    assert not harness_history(roots, key)["downloads"]
    with pytest.raises(ValueError, match="Inconsistent edit|Edit outside"):
        audit_search(folder)


def test_selected_id_must_be_checked_after_pending_dockings(harness):
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="fixture")
    harness.tool("edit_ligand", dict(parent_id="c0000", edits=[edit]))
    with pytest.raises(ValueError, match="pending"):
        harness.tool("submit_candidate", {"candidate_id": "c0000"})
    assert not harness.closed


def test_insufficient_budget_for_required_search_spends_nothing(harness, monkeypatch):
    harness.task.codex.max_tool_calls = 7
    harness.evidence.mode = "required"
    harness.evidence.tools = ["read_pdb_entry"]
    harness.evidence.assays = {"target_id": "target", "rows": []}
    sent = mock_service(monkeypatch, [])
    with pytest.raises(openai_api.ModelError, match="tool_call_budget"):
        codex_harness.run_codex(harness)
    assert not sent and not harness.tool_calls and not harness.api_usage["requests"]


def test_bad_second_item_cannot_partially_edit(harness):
    harness.task.budget.candidates_per_step = 2
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="test")
    with pytest.raises(ValueError, match="atom_index"):
        harness.tool(
            "edit_ligand", dict(parent_id="c0000", edits=[edit, dict(edit, atom_index=-1)])
        )
    assert not harness.steps and not harness.proposals and len(harness.records) == 1


def test_duplicate_json_fields_and_equivalent_sites_are_rejected():
    with pytest.raises(ValueError, match="Repeated JSON field"):
        json.loads('{"atom_index":0,"atom_index":1}', object_pairs_hook=openai_api._unique_fields)
    one = {"atom_index": 3, "operation": "attach", "fragment_smiles": "[*]F"}
    two = dict(one, atom_index=3.0, rationale="changed")
    assert openai_api._edit_key(one) == openai_api._edit_key(two)
    result = openai_api._invoke(None, "edit_ligand", {"edits": [one, two]}, None)
    assert "distinct" in result["error"]


def test_replacement_menu_respects_bonds_before_scoring(harness):
    from ligand_opt.harness_stages import _options

    menu = _options(harness, harness.initial)
    assert "F" in menu["replace_atom", 0]  # terminal carbon
    assert "F" not in menu["replace_atom", 1]  # two retained single bonds
    assert "O" in menu["replace_atom", 1]
    assert ("replace_atom", 4) not in menu  # protected scaffold
    assert harness.calls == 1 and harness.proposals == 0
