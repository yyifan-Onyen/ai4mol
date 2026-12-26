"""Exercise both MCP registries on localhost using frozen data. Never call a model or dock."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from ligand_opt.docking import pocket_context
from ligand_opt.edit_policy import digest
from ligand_opt.mcp_tools import TOOL_NAMES, create_mcp, serve_tools
from ligand_opt.models import Task
from ligand_opt.molecular_audit import audit_search
from ligand_opt.research import PURPOSES
from ligand_opt.review_agent import ReviewTools
from ligand_opt.session import MolecularSession
from ligand_opt.utils import sha256


def invalid_arguments(schema, args):
    """Change one thing at a time, starting from an accepted argument shape."""
    validator = Draft202012Validator(schema)
    validator.validate(args)
    yield "extra", {**args, "_unknown": True}
    for key in schema.get("required", []):
        yield f"missing/{key}", {k: v for k, v in args.items() if k != key}
    for key in schema["properties"]:
        wrong = {**args, key: {"_invalid_type": True}}
        if not validator.is_valid(wrong):
            yield f"type/{key}", wrong
    if args.get("edits"):
        first, *tail = args["edits"]
        for key, value in (("_unknown", True), ("atom_index", True)):
            yield f"nested/{key}", {**args, "edits": [{**first, key: value}, *tail]}


async def exercise(address, token, names, drive, state):
    async with httpx.AsyncClient(trust_env=False) as client:
        for headers in ({}, {"Authorization": f"Bearer {token}x"}):
            if (await client.post(address, json={}, headers=headers)).status_code != 401:
                raise RuntimeError("Unexpected unauthenticated access")
    async with (
        httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, trust_env=False) as http,
        streamable_http_client(address, http_client=http) as (reader, writer, _),
        ClientSession(reader, writer) as client,
    ):
        await client.initialize()
        registry = {t.name: t for t in (await client.list_tools()).tools}
        assert set(registry) == set(names)
        seen, probes = [], {}
        before = state()
        assert (await client.call_tool("unregistered_tool", {})).isError
        assert state() == before

        async def call(name, **args):
            schema = registry[name].inputSchema
            assert schema["additionalProperties"] is False
            validator = Draft202012Validator(schema)
            validator.validate(args)
            if name not in probes:
                checks = []
                before = state()
                # Check the invalid twin immediately before the valid call, while the
                # tool is usable. A closed session must not cause a false positive.
                for case, bad in invalid_arguments(schema, args):
                    assert not validator.is_valid(bad), (name, case)
                    assert (await client.call_tool(name, bad)).isError, (name, case)
                    assert before == state(), (name, case, "side effect")
                    checks.append(case)
                probes[name] = dict(
                    refused=checks, state_unchanged=True, schema_sha256=digest(schema)
                )
            reply = await client.call_tool(name, args)
            assert not reply.isError, name
            result = reply.structuredContent
            if result is None:
                (message,) = reply.content
                result = json.loads(message.text)
            assert isinstance(result, dict), name
            assert "error" not in result
            seen.append(name)
            return result

        details = await drive(call)
        assert set(seen) == set(names)
        for name, count in Counter(seen).items():
            probes[name]["accepted"] = count
        return dict(
            names=sorted(names),
            calls=len(seen),
            refused_extras=sum("extra" in v["refused"] for v in probes.values()),
            refused_arguments=sum(len(v["refused"]) for v in probes.values()),
            refused_unknown_tool=True,
            authentication_denials=2,
            probes=probes,
            **details,
        )


def molecular(archive, folder):
    audit = audit_search(archive)
    protocol = json.loads((archive / "protocol.json").read_text())
    task = Task.model_validate(protocol["task"])
    log = list(map(json.loads, (archive / "tool_calls.jsonl").read_text().splitlines()))
    selected = audit["submitted"]

    def frozen(smiles, task, directory, seed):
        root = archive / "candidates" / directory.name
        assert json.loads((root / "request.json").read_text()) == {
            "smiles": smiles,
            "seed": seed % 2147483646 + 1,
            "task": task.model_dump(mode="json"),
        }
        shutil.copytree(root, directory)
        return dict(
            json.loads((root / "docking.json").read_text()), pose_sdf=str(directory / "best.sdf")
        )

    session = MolecularSession(
        task, folder, "interactive", protocol["seed"], frozen, pocket_context
    )
    session.initialize()

    async def replay(call):
        # The extra diagnostics run after the last edit, keeping the old evidence IDs intact.
        for row in log[:-1]:
            result = await call(row["tool"], **row["arguments"])
            for key in (
                "score",
                "candidate_id",
                "evidence_id",
                "smiles",
                "hits",
                "shared_residues",
            ):
                if key in row["result"]:
                    assert result[key] == row["result"][key]
        for tool in session.evidence.tools:
            if session.tool_counts[tool] == 0:
                result = await call(tool)
                assert result["data"] and result["evidence_id"] == session.tool_calls
        history = await call("get_history")
        assert history["total"] == len(session.records)
        failure = await call("review_failures")
        assert failure["event_count"] == len(failure["events"])
        poses = await call("inspect_pose_agreement", candidate_id=selected)
        assert poses["pose_count"] == len(poses["rmsd_to_top_pose_angstrom"]) + 1
        submitted = (await call("submit_candidate", candidate_id=selected))["submitted"]
        assert submitted == log[-1]["result"]["submitted"]
        assert session.calls == len(audit["evaluated"]) and not session.cached_evaluations
        return dict(
            source=sha256(archive / "tool_calls.jsonl"),
            selected=selected,
            poses=poses["pose_count"],
            frozen_dockings=session.calls,
        )

    def state():
        return digest(
            [
                session.tool_calls,
                session.steps,
                session.proposals,
                session.calls,
                session.cached_evaluations,
                session.tool_errors,
                session.submitted,
                session.records,
                {k.name: sha256(k) for k in folder.glob("*.jsonl")},
            ]
        )

    with serve_tools(create_mcp(session)) as (address, token):
        return asyncio.run(exercise(address, token, TOOL_NAMES, replay, state))


class OfflineReview:
    seq = 0

    def emit(self, *args, **kwargs):
        self.seq += 1
        return self.seq

    def observe(self, step, *args, **kwargs):
        number = self.emit()
        return dict(tool=step[0], decision=number, evidence=number, verdict="fixture"), None


def review():
    # Test the RPC interface and ordered plan only, without remote providers.
    tools = ReviewTools(OfflineReview(), "offline", [(t,) for t in PURPOSES], [])

    async def checks(call):
        assert (await call("set_review_plan", steps=list(PURPOSES)))["remaining"] == list(PURPOSES)
        ids = []
        for name in PURPOSES:
            result = await call(name)
            assert result["verdict"] == "fixture"
            ids.append(result["evidence"])
        assert (await call("submit_review", evidence_ids=ids))["submitted"] and tools.submitted
        return dict(offline_fixture=True, evidence=len(ids))

    def state():
        return digest(
            [
                tools.review.seq,
                tools.calls,
                tools.pending,
                tools.findings,
                tools.plan_id,
                tools.submitted,
                tools.closed,
            ]
        )

    with serve_tools(tools.service()) as (address, token):
        return asyncio.run(
            exercise(address, token, [*PURPOSES, "set_review_plan", "submit_review"], checks, state)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Completed serial ABL1 run with all references")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions")
    logging.getLogger().setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory() as d:
        result = dict(
            molecular=molecular(args.archive.resolve(), Path(d) / "probe"),
            review=review(),
            api_requests=0,
            live_dockings=0,
        )
        print(json.dumps(result, indent=2))
