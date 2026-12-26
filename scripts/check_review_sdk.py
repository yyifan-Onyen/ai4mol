"""Offline exercise of all review operations through the OpenAI SDK and local FastMCP.

The registered review checks are fixtures. No model, remote provider or docking work is run.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import httpx
from check_mcp_tools import OfflineReview
from jsonschema import Draft202012Validator

from ligand_opt import openai_api
from ligand_opt.research import PURPOSES
from ligand_opt.review_agent import INSTRUCTIONS, LIMIT, TIMEOUT, ReviewTools
from ligand_opt.utils import source_sha256


def probe(rounds):
    """Read each new evidence ID from the previous tool observation, just as a client must."""
    names = list(PURPOSES)
    assert sorted(k for seq in rounds for k in seq) == sorted(names)
    operations = [
        op
        for seq in rounds
        for op in [("set_review_plan", dict(steps=seq)), *((k, {}) for k in seq)]
    ]
    operations.append(("submit_review", None))
    assert len(operations) <= LIMIT
    review = OfflineReview()
    agent = ReviewTools(review, "offline", [(n,) for n in names], [])
    evidence, turns, arguments = [], [], []

    def respond(_, request):
        assert (
            request.method == "POST"
            and str(request.url) == openai_api.BASE_URL + "/chat/completions"
        )
        assert request.headers["authorization"] == "Bearer review-fixture"
        body = json.loads(request.content)
        assert body["model"] == "gpt-5.4-nano" and body["tool_choice"] == "required"
        assert body["parallel_tool_calls"] is False
        menu = {t["function"]["name"]: t["function"] for t in body["tools"]}
        index = len(arguments)
        assert len(turns) == index
        if index:
            prev = body["messages"][-1]
            assert prev["role"] == "tool" and prev["tool_call_id"] == f"fixture-{index}"
            observed = json.loads(prev["content"])
            if operations[index - 1][0] in PURPOSES:
                assert observed["verdict"] == "fixture" and observed["evidence"] not in evidence
                evidence.append(observed["evidence"])
        name, params = operations[index]
        if name == "submit_review":
            assert len(evidence) == len(PURPOSES)
            assert set(menu) == {"submit_review"}
            params = dict(evidence_ids=evidence.copy())
        if name in PURPOSES:
            assert list(menu) == [name]
        if name == "set_review_plan":
            ids = menu[name]["parameters"]["properties"]["steps"]
            assert set(ids["items"]["enum"]) == set(names) - {r["tool"] for r in turns}
            assert ids["maxItems"] >= len(params["steps"])
        assert name in menu and menu[name]["strict"]
        Draft202012Validator(menu[name]["parameters"]).validate(params)
        arguments.append(params)
        call = dict(
            type="function",
            id=f"fixture-{index + 1}",
            function=dict(name=name, arguments=json.dumps(params)),
        )
        return httpx.Response(
            200,
            json=dict(
                id=f"response-{index + 1}",
                model=body["model"],
                created=1,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(role="assistant", content=None, tool_calls=[call]),
                    )
                ],
                usage=dict(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            ),
        )

    with (
        patch.dict(os.environ, OPENAI_API_KEY="review-fixture"),
        patch.object(httpx.HTTPTransport, "handle_request", respond),
        patch("socket.socket.connect", side_effect=AssertionError("No network during review test")),
    ):
        openai_api.agent(
            agent.service(),
            INSTRUCTIONS,
            "Offline protocol check.",
            submitted=lambda: agent.submitted,
            usage=agent.usage,
            timeout=TIMEOUT,
            budget=LIMIT,
            tool_schemas=agent.schemas,
            trace=turns.append,
        )
    assert agent.submitted and not agent.pending and not agent.schemas()
    assert agent.calls == len(turns) == len(arguments) == len(operations)
    assert not agent.usage["rejected_calls"] and [r["evidence"] for r in agent.findings] == evidence
    for (name, _), turn, params in zip(operations, turns, arguments, strict=True):
        assert turn["tool"] == name and turn["status"] == "returned" and name in turn["offered"]
        assert openai_api.mcp_arguments_digest(name, params) == turn["mcp_arguments_sha256"]
    return dict(plans=rounds, evidence=evidence, turns=turns, arguments=arguments)


def check():
    names = list(PURPOSES)
    pivot = len(names) // 2
    return dict(
        mode="OpenAI SDK HTTP fixture + FastMCP + offline review observations",
        source=source_sha256(),
        api_requests=0,
        provider_requests=0,
        runs=[probe([names]), probe([names[:pivot], names[pivot:]])],
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print(json.dumps(check(), indent=2))
