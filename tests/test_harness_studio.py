"""Protocol tests for the read-only Studio connection. Never start a model or design job."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from ligand_opt import openai_api, review_agent
from ligand_opt.activity import Journal
from ligand_opt.harness_history import harness_history
from ligand_opt.mcp_tools import serve_tools
from ligand_opt.research import Question, Review
from ligand_opt.utils import write_json

KEY = "b" * 32


def review_at(root, **kw):
    task = Question(engine="codex", **kw)
    db = Journal(root)
    db.emit(KEY, "task.created", "understand", task.state(), actor="user")
    return Review(db, root, KEY, task)


def test_pin_and_unavailable_model(monkeypatch, tmp_path):
    def unavailable(*args):
        raise openai_api.ModelError("api_model_unavailable")

    monkeypatch.setattr(openai_api, "api_key", unavailable)
    assert review_agent.check_access() == dict(
        model="gpt-5.4-nano", available=False, reason="api_model_unavailable"
    )
    review = review_at(tmp_path, question="Identify P00520")
    review.run()
    log = review.journal.export(KEY)
    assert log["run"]["status"] == "failed"
    assert log["events"][-1]["data"]["reason"] == "api_model_unavailable"
    assert "private_account_info" not in json.dumps(log)
    assert not any(e["actor"] == "model" or e["event"].startswith("tool.") for e in log["events"])


@pytest.mark.parametrize(
    "kw",
    [
        {"question": "offline check P00520"},
        {"question": "核对物种 P00520", "constraints": "禁止联网"},
        {"question": "Generate new molecules for P00520"},
        {"question": "查文献"},
    ],
)
def test_no_network_for_offline_missing_or_unsupported(monkeypatch, tmp_path, kw):
    monkeypatch.setattr(
        review_agent, "run_review", lambda *a: pytest.fail("unexpected external call")
    )
    review = review_at(tmp_path, **kw)
    review.run()
    assert review.journal.export(KEY)["run"]["status"] == "needs_input"


def test_authenticated_mcp_and_evidence_binding(tmp_path):
    pytest.importorskip("mcp")
    import httpx
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    review = review_at(tmp_path, question="Check my dataset", table="id,split\nPRIVATE,test")
    tools = review_agent.ReviewTools(
        review,
        "dataset",
        [
            (
                "table_audit",
                {"bytes": 22},
                "live",
                lambda: {"cross_split_ids": 2, "private": "PRIVATE"},
            ),
            ("snapshot_lookup", {"identifier": "P00520"}, "snapshot", lambda: {"found": True}),
        ],
        [],
    )
    assert "PRIVATE" not in tools.request()

    async def invoke(address, token):
        async with httpx.AsyncClient(trust_env=False) as bare:
            assert (await bare.post(address)).status_code == 401
        async with httpx.AsyncClient(
            headers={"Authorization": "Bearer " + token}, trust_env=False
        ) as client:
            async with streamable_http_client(address, http_client=client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    names = {t.name for t in (await session.list_tools()).tools}
                    assert names == {
                        "table_audit",
                        "snapshot_lookup",
                        "set_review_plan",
                        "submit_review",
                    }

                    async def tool(name, **kw):
                        response = await session.call_tool(name, kw)
                        assert not response.isError
                        return json.loads(response.content[0].text)

                    assert "error" in await tool("set_review_plan", steps=["unknown"])
                    assert "error" in await tool("table_audit")
                    await tool("set_review_plan", steps=["table_audit"])
                    first = await tool("table_audit")
                    assert first["verdict"] == "overlap_detected" and "PRIVATE" not in str(first)
                    assert "error" in await tool("submit_review", evidence_ids=[999])
                    await tool("set_review_plan", steps=["snapshot_lookup"])
                    second = await tool("snapshot_lookup")
                    ids = [first["evidence"], second["evidence"]]
                    assert (await tool("submit_review", evidence_ids=ids))["submitted"]

    with serve_tools(tools.service()) as endpoint:
        asyncio.run(invoke(*endpoint))
    review.finish("dataset", tools.findings, [])
    events = review.journal.export(KEY)["events"]
    assert [e["actor"] for e in events if e["event"] == "tool.started"] == ["model", "model"]
    assert [e["actor"] for e in events if e["event"] == "tool.completed"] == ["tool", "tool"]
    assert [e["actor"] for e in events if e["event"] == "decision.recorded"] == ["rule", "rule"]
    assert [e["event"] for e in events if e["actor"] == "model"][-1] == "agent.submitted"
    assert events[-1]["status"] == "completed"


def test_free_text_alone_is_not_success(tmp_path, monkeypatch):
    review = review_at(tmp_path, question="核对 P00520")
    tools = review_agent.ReviewTools(
        review, "identity", [("snapshot_lookup", {}, "snapshot", lambda: {})], []
    )
    monkeypatch.setattr(openai_api, "api_key", lambda: "test")
    monkeypatch.setattr(
        openai_api,
        "complete",
        lambda *a, **kw: SimpleNamespace(
            model=openai_api.MODEL,
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))],
        ),
    )
    with pytest.raises(openai_api.ModelError, match="codex_no_submission"):
        openai_api.agent(
            tools.service(),
            "review",
            tools.request(),
            submitted=lambda: tools.submitted,
            usage={},
            timeout=30,
            budget=5,
        )
    assert not tools.submitted


def test_harness_observer_follows_only_complete_records(tmp_path):
    root = tmp_path / "runs"
    folder = root / "run1"
    write_json(
        folder / "protocol.json",
        dict(
            method="codex",
            started_at="2026-11-01T00:00:00+00:00",
            task={"task_id": "history", "target": {"name": "example"}},
        ),
    )
    write_json(
        folder / "codex_metadata.json",
        dict(model="historical-model", instructions="SECRET", authentication="api_key"),
    )
    (root / "alias").symlink_to(folder)
    (item,) = harness_history([root])
    assert item["status"] == "unconfirmed" and item["model"] == "historical-model"
    assert harness_history([root], "../run1") is None
    row = dict(
        index=1,
        tool="get_history",
        arguments={"offset": 0, "secret": "SECRET"},
        result={"candidates": [{"private": "SECRET"}], "total": 2},
    )
    log = folder / "tool_calls.jsonl"
    log.write_text(json.dumps(row))
    assert not harness_history([root], item["id"])["calls"]
    log.write_text(json.dumps(row) + "\n")
    write_json(folder / "summary.json", {"status": "completed", "tool_calls": 1})
    read = harness_history([root], item["id"])
    assert "SECRET" not in json.dumps(read)
    assert read["status"] == "completed" and read["count_matches"]
    assert read["calls"][0]["observation"] == {"candidates_count": 1, "total": 2}
    action = dict(operation="attach", atom_index=16, fragment_smiles="[*]Cl")
    edit = dict(
        index=1,
        tool="edit_ligand",
        arguments=dict(parent_id="c0000", evidence_ids=[3, 4], evidence_note="SECRET",
                       edits=[dict(action, rationale="SECRET")]),
        result={"candidates": [{"candidate_id": "c0001", "status": "pending", "smiles": "SECRET"}]},
    )
    log.write_text(json.dumps(edit) + "\n")
    call = harness_history([root], item["id"])["calls"][0]
    assert call["input"]["edits"] == [action] and call["input"]["evidence_ids"] == [3, 4]
    assert call["observation"]["candidates"] == [dict(candidate_id="c0001", status="pending")]
    assert "SECRET" not in json.dumps(call)
    log.write_text(json.dumps(dict(row, index=3)) + "\n")
    assert harness_history([root], item["id"]) == {"error": "invalid_log"}
    log.unlink()
    log.symlink_to(folder / "protocol.json")
    assert harness_history([root], item["id"]) == {"error": "invalid_log"}


def test_api_only_on_explicit_request(monkeypatch, tmp_path):
    monkeypatch.setattr(
        openai_api, "api_key", lambda: pytest.fail("offline request used a credential")
    )
    q = Question(question="offline check P00520", engine="codex_api")
    db = Journal(tmp_path)
    db.emit(KEY, "task.created", "understand", q.state(), actor="user")
    Review(db, tmp_path, KEY, q).run()
    assert db.history()[0]["requested_model"] == "gpt-5.4-nano"
    saved = db.export(KEY)
    assert "credential" not in str(saved)
    assert saved["run"]["status"] == "needs_input"
    assert not any(e["event"].startswith("agent.") for e in saved["events"])


def test_api_preflight_does_not_change_credentials(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "unrelated")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(openai_api, "ENV_FILE", openai_api.ENV_FILE.with_name("missing-test-only"))
    assert review_agent.check_access(api=True) == dict(
        model=openai_api.MODEL, available=False, reason="api_key_missing"
    )


def test_read_only_plan_exposes_only_remaining_tools(tmp_path):
    review = review_at(tmp_path, question="Check my dataset", table="id,split\nA,test")
    tools = review_agent.ReviewTools(
        review,
        "dataset",
        [
            ("table_audit", {}, "live", lambda: {"cross_split_ids": 0}),
            ("snapshot_lookup", {}, "snapshot", lambda: {"found": True}),
        ],
        [],
    )
    assert list(tools.schemas()) == ["set_review_plan"]
    tools.plan(["table_audit", "snapshot_lookup"])
    assert list(tools.schemas()) == ["table_audit"]
    first = tools.tool("table_audit")()
    assert list(tools.schemas()) == ["snapshot_lookup"]
    second = tools.tool("snapshot_lookup")()
    assert list(tools.schemas()) == ["submit_review"]
    schema = tools.schemas()["submit_review"]["properties"]["evidence_ids"]
    assert schema["items"]["enum"] == [first["evidence"], second["evidence"]]
    assert schema["minItems"] == schema["maxItems"] == 2


def test_read_only_nano_review_through_sdk_and_mcp(tmp_path, monkeypatch):
    import httpx

    from ligand_opt.research import audit_table

    table = "id,split\nPRIVATE1,train\nPRIVATE2,test"
    review = review_at(tmp_path, question="Check my dataset", table=table)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-credential")
    sent = []

    def reply(self, request):
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-credential"
        assert b"PRIVATE" not in request.content
        payload = json.loads(request.content)
        assert payload["model"] == "gpt-5.4-nano" and payload["tool_choice"] == "required"
        assert payload["parallel_tool_calls"] is False
        (tool,) = payload["tools"]
        fn = tool["function"]
        assert fn["strict"]
        name = fn["name"]
        assert name == ("set_review_plan", "table_audit", "submit_review")[len(sent)]
        if name == "set_review_plan":
            args = {"steps": ["table_audit"]}
        elif name == "submit_review":
            previous = json.loads(payload["messages"][-1]["content"])
            enum = fn["parameters"]["properties"]["evidence_ids"]["items"]["enum"]
            assert enum == [previous["evidence"]]
            args = {"evidence_ids": enum}
        else:
            args = {}
        sent.append(name)
        call = dict(id=f"c{len(sent)}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        message = dict(role="assistant", content=None, tool_calls=[call])
        return httpx.Response(
            200, json=dict(
                id=f"review-{len(sent)}", model=openai_api.MODEL,
                object="chat.completion", created=1,
                choices=[dict(index=0, finish_reason="tool_calls", message=message)],
                usage=dict(prompt_tokens=5, completion_tokens=3, total_tokens=8),
            ),
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    step = ("table_audit", {}, "live", lambda: audit_table(table))
    review_agent.run_review(review, "dataset", [step], [])
    archive = review.journal.export(KEY)
    assert archive["run"]["status"] == "completed" and len(sent) == 3
    completed = next(e for e in archive["events"] if e["event"] == "agent.completed")
    assert completed["data"]["usage"]["attempted_tool_calls"] == 3
    assert completed["data"]["usage"]["input_tokens"] == 15
    assert "PRIVATE" not in json.dumps(archive)


def test_direct_review_cannot_replace_pending_checks_or_skip_to_submit(tmp_path):
    """A client with the full MCP registry must follow the same queue as the model."""
    from ligand_opt.openai_api import _invoke

    review = review_at(tmp_path, question="Check the data", table="id,split\nA,test")
    tools = review_agent.ReviewTools(
        review,
        "dataset",
        [
            ("table_audit", {}, "live", lambda: {"cross_split_ids": 0}),
            ("snapshot_lookup", {}, "snapshot", lambda: {"found": True}),
            ("binder_snapshot", {}, "snapshot", lambda: {"found": True}),
        ],
        [],
    )
    server = tools.service()

    def call(name, **kwargs):
        return _invoke(server, name, kwargs, None)

    queue = ["table_audit", "snapshot_lookup"]
    assert call("set_review_plan", steps=queue)["remaining"] == queue
    first = call("table_audit")
    plan_id = tools.plan_id
    assert "error" in call("set_review_plan", steps=["binder_snapshot"])
    assert tools.plan_id == plan_id and tools.pending == ["snapshot_lookup"]
    assert "error" in call("submit_review", evidence_ids=[first["evidence"]])
    second = call("snapshot_lookup")
    assert call("set_review_plan", steps=["binder_snapshot"])["remaining"] == ["binder_snapshot"]
    third = call("binder_snapshot")
    evidence = [r["evidence"] for r in (first, second, third)]
    assert call("submit_review", evidence_ids=evidence) == {"submitted": True}


def test_review_keeps_enough_direct_and_model_calls_to_submit(tmp_path):
    review = review_at(tmp_path, question="Check records", table="id,split\nA,test")
    tools = review_agent.ReviewTools(
        review,
        "dataset",
        [
            ("table_audit", {}, "live", lambda: {"cross_split_ids": 0}),
            ("snapshot_lookup", {}, "snapshot", lambda: {"found": True}),
        ],
        [],
    )
    tools.calls = review_agent.LIMIT - 3
    assert tools.schemas()["set_review_plan"]["properties"]["steps"]["maxItems"] == 1
    assert "error" in tools.plan(["table_audit", "snapshot_lookup"])
    assert not tools.pending and tools.plan_id is None and not tools.schemas()
    tools.calls = 0
    tools.usage["attempted_tool_calls"] = review_agent.LIMIT - 2
    assert "error" in tools.plan(["table_audit", "snapshot_lookup"])
    assert not tools.pending and not tools.schemas()


def test_review_sdk_reaches_every_tool_and_can_use_last_turn_to_submit(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_review_sdk

    proof = check_review_sdk.check()
    assert proof["api_requests"] == proof["provider_requests"] == 0
    assert [len(r["turns"]) for r in proof["runs"]] == [15, review_agent.LIMIT]
    for case in proof["runs"]:
        assert case["turns"][-1]["tool"] == "submit_review"
        assert len(set(case["evidence"])) == len(review_agent.PURPOSES)
