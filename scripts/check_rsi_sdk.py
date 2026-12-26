"""Replay local or successful nano actions through the SDK with no network or new dockings."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
from jsonschema import Draft202012Validator

from ligand_opt import glue, glue_run, openai_api, runner
from ligand_opt.edit_policy import load_policy
from ligand_opt.models import Task
from ligand_opt.molecular_audit import audit_search
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, source_sha256, write_json


def check(source: Path, policy: Path | None = None, glue_data: Path | None = None):
    protocol = read(source / "protocol.json")
    task = Task.model_validate(protocol["task"])
    original = audit_search(source, task.target.assays)
    assert protocol["method"] in {"codex", "rsi"} and original["calls"] > 0
    calls = lines(source / "tool_calls.jsonl")
    turns = []
    if protocol["method"] == "codex":
        turns = lines(source / "model_turns.jsonl")
        assert len(turns) == len(calls) == original["verified_model_turns"]
        assert all(t["status"] == "returned" for t in turns)
        if (source / "edit_policy.json").exists():
            stored = source / "edit_policy.json"
            if policy is None:
                policy = stored
            assert load_policy(policy) == load_policy(stored)
        else:
            assert policy is None
    if glue_data is not None:
        assert turns and policy is None
        menu = read(source / "prescreen.json")
        info = glue_run.verified_inputs(glue_data)
        glue_run.checked_panel(source, menu, info)
    else:
        assert not (source / "prescreen.json").exists(), "Supply --glue-data for a panel"
    sizes = []
    proposals = []
    actions = []
    worker_keys = set()

    def frozen(smiles, actual, directory, seed):
        worker = source / "candidates" / directory.name
        assert directory.parent.name == "candidates"
        assert read(worker / "request.json") == dict(
            smiles=smiles, task=actual.model_dump(mode="json"), seed=seed % 2147483646 + 1
        )
        key = sha256(worker / "request.json")
        assert key not in worker_keys
        worker_keys.add(key)
        shutil.copytree(worker, directory)
        result = dict(read(directory / "docking.json"), pose_sdf=str(directory / "best.sdf"))
        if glue_data is not None:
            write_json(directory / "docking.json", result)
        return result

    def respond(self, request):
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert (
            request.method == "POST"
            and request.headers["authorization"] == "Bearer local-placeholder"
        )
        payload = json.loads(request.content)
        assert payload["model"] == openai_api.MODEL == "gpt-5.4-nano"
        assert payload["tool_choice"] == "required" and not payload["parallel_tool_calls"]
        offered = {r["function"]["name"]: r["function"] for r in payload["tools"]}
        call = calls[len(sizes)]
        name = call["tool"]
        assert name in offered and offered[name]["strict"]
        if turns:
            turn = turns[len(sizes)]
            assert turn["turn"] == turn["tool_index"] == call["index"] == len(sizes) + 1
            assert turn["tool"] == name and turn["offered"] == list(offered)
            actual = {
                key: openai_api.schema_digest(fn["parameters"]) for key, fn in offered.items()
            }
            assert turn["schemas_sha256"] == actual, (name, turn["turn"], "schema mismatch")
            assert turn["mcp_arguments_sha256"] == openai_api.mcp_arguments_digest(
                name, call["arguments"]
            )
        if len(sizes) + 1 != len(calls):
            assert "submit_candidate" not in offered
        else:
            assert set(offered) == {"submit_candidate"}
        schema = offered[name]["parameters"]
        args = dict(call["arguments"])
        if name == "search_assay_evidence":
            assert args.pop("limit") == 5 and args.pop("min_similarity") == 0.4
        if name == "edit_ligand":
            if "evidence_ids" not in schema["properties"]:
                assert not args.pop("evidence_ids") and not args.pop("evidence_note")
            edits = schema["properties"]["edits"]
            hints = edits.get("description", "")
            if glue_data is not None:
                assert "atom_index" in hints
                hints = ""
            else:
                assert bool(hints) == bool(policy)
            if hints:
                advice = json.loads(hints[hints.index("[") :])
                assert advice and len(advice) <= 5
                for hint in advice:
                    assert set(hint) == {"operation", "atom_index", "fragment_smiles", "rank_score"}
                    item = dict(hint, rationale="checking a permitted hint")
                    del item["rank_score"]
                    Draft202012Validator(edits["items"]).validate(item)
                proposals.append((args["parent_id"], advice))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(args)
        sizes.append(len(request.content))
        actions.append(name)
        fn = dict(
            type="function",
            id=f"mock-call-{len(sizes)}",
            function=dict(name=name, arguments=json.dumps(args, separators=(",", ":"))),
        )
        return httpx.Response(
            200,
            json=dict(
                id=f"mock-response-{len(sizes)}",
                model=openai_api.MODEL,
                object="chat.completion",
                created=1,
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(role="assistant", content=None, tool_calls=[fn]),
                    )
                ],
                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            ),
        )

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(os.environ, OPENAI_API_KEY="local-placeholder"),
        patch.object(httpx.HTTPTransport, "handle_request", respond),
        patch.object(runner, "dock", frozen),
        patch.object(glue, "dock", frozen),
        patch("socket.socket.connect", side_effect=AssertionError("No network in SDK check")),
    ):
        out = Path(tmp) / "sdk"
        if glue_data is not None:
            summary = glue.run_panel(glue_data, out, menu, openai_api.MODEL)
            glue_run.checked_panel(out, menu, info)
        else:
            summary = runner.run_task(
                task, out, method="codex", seed=protocol["seed"], edit_policy=policy
            )
        assert summary["status"] == "completed", summary.get("error")
        proof = audit_search(out, task.target.assays)
        assert proof["calls"] == proof["verified_model_turns"] == original["calls"] == len(sizes)
        assert proof["submitted"] == original["submitted"]
        assert not summary["api_usage"]["rejected_calls"] and not proof["tool_errors"]
        assert [r["arguments"] for r in calls] == [
            r["arguments"] for r in lines(out / "tool_calls.jsonl")
        ]
        if turns:
            keys = (
                "turn",
                "offered",
                "schemas_sha256",
                "status",
                "tool",
                "mcp_arguments_sha256",
                "tool_index",
            )
            for before, after in zip(turns, lines(out / "model_turns.jsonl"), strict=True):
                assert all(before[k] == after[k] for k in keys)
            assert original["evaluated"] == proof["evaluated"]
            # The surrounding SDK messages carry fixture IDs. The molecular service
            # itself must emit the same tool arguments and observations at every step.
            for old, new in zip(calls, lines(out / "tool_calls.jsonl"), strict=True):
                assert old == new, (old["index"], old["tool"], "tool output changed")
        saved = [
            (r["parent_id"], r["suggestions"])
            for r in lines(out / "decisions.jsonl")
            if r["stage"] == "edit_advice"
        ]
        assert saved == proposals
        return dict(
            transport="SDK HTTP fixture + FastMCP",
            source_method=protocol["method"],
            source_engine=protocol["source_sha256"],
            replay_engine=source_sha256(),
            original_turns_checked=len(turns),
            original_turns_sha256=sha256(source / "model_turns.jsonl") if turns else None,
            api_requests_sent=0,
            new_dockings=0,
            input_sha256=original["tool_calls_sha256"],
            replay_sha256=proof["tool_calls_sha256"],
            replayed_dockings=len(worker_keys),
            model=openai_api.MODEL,
            policy=load_policy(policy)["sha256"] if policy else None,
            actions=actions,
            tools=proof["calls"],
            advisory_batches=len(proposals),
            submitted=proof["submitted"],
            request_bytes=sum(sizes),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--glue-data", type=Path, help="Frozen CRBN/YY1 inputs for a nano panel")
    args = parser.parse_args()
    print(json.dumps(check(args.run.resolve(), args.policy, args.glue_data), indent=2))
