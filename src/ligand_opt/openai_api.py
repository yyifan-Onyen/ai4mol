"""OpenAI Chat Completions with explicit model selection and response verification."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values
from openai import APIError, APITimeoutError, OpenAI

from .utils import redact

MODEL = "gpt-5.4-nano"
AGENT_MODELS = (MODEL, "gpt-5.5")
BASE_URL = "https://api.openai.com/v1"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
IDENTITY = {"provider": "openai", "authentication": "api_key", "model": MODEL}


class ModelError(RuntimeError):
    """Only static error codes may leave this boundary."""


def require_model(model):
    if model not in (None, MODEL):
        raise ModelError(f"Only OpenAI {MODEL} is enabled")
    return MODEL


def require_agent_model(model):
    if model not in AGENT_MODELS:
        raise ModelError(f"Only OpenAI {', '.join(AGENT_MODELS)} enabled for the agent")
    return model


def api_key():
    key = os.getenv("OPENAI_API_KEY")
    if not key and ENV_FILE.is_file():
        key = dotenv_values(ENV_FILE, interpolate=False).get("OPENAI_API_KEY")
    if not key or not key.strip():
        raise ModelError("api_key_missing")
    return key.strip()


def client():
    return OpenAI(
        base_url=BASE_URL,
        api_key=api_key(),
        max_retries=0,
        timeout=90,
        http_client=httpx.Client(follow_redirects=False, timeout=90),
    )


def complete(connection, messages, *, model=MODEL, limit=2048, timeout=90, **options):
    require_agent_model(model)
    if model == "gpt-5.5":
        # Chat Completions accepts function tools on this model only with effort "none".
        # The separate, structured reflection request has no function tools.
        options.setdefault("reasoning_effort", "none" if options.get("tools") else "low")
    try:
        response = connection.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=limit, timeout=timeout, **options
        )
    except APITimeoutError:
        raise ModelError("codex_timeout") from None
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        reason = {
            401: "api_access_denied",
            403: "api_access_denied",
            404: "api_model_unavailable",
            429: "api_limit",
            400: "api_invalid_request",
        }.get(status, "api_unavailable")
        raise ModelError(reason) from None
    if not re.fullmatch(re.escape(model) + r"(?:-\d{4}-\d\d-\d\d)?", response.model or ""):
        raise ModelError("codex_model_changed")
    if not response.choices or response.choices[0].finish_reason not in {"stop", "tool_calls"}:
        raise ModelError("model_incomplete")
    return response


def check(model=None):
    require_model(model)
    with client() as connection:
        reply = complete(
            connection, [{"role": "user", "content": "Reply with OK."}], limit=1024, timeout=30
        )
    if not reply.choices[0].message.content:
        raise ModelError("model_incomplete")
    return {**IDENTITY, "resolved_model": reply.model}


def _compact(name, result):
    """Keep scientific records intact locally and avoid replaying full poses or task state."""

    def best(value):
        return (
            {k: value[k] for k in ("candidate_id", "score", "feasible") if k in value}
            if value
            else None
        )

    if name == "inspect_ligand" and "atom_table" in result:
        columns = ["index", "element", "aromatic", "hydrogens", "degree"]
        geometry = {
            r["ligand_atom_index"]: r
            for r in result.get("contacts", {}).get("ligand_atom_geometry", [])
        }
        values = [[r[k] for k in columns] for r in result["atom_table"]]
        if geometry and all(row[0] in geometry for row in values):
            columns.extend(["nearest_distance_A", "protein_neighbors_4A"])
            for row in values:
                site = geometry[row[0]]
                row.extend(
                    [site["nearest_distance_angstrom"], site["protein_heavy_atoms_within_4A"]]
                )
        result = {
            **result,
            "atom_columns": columns,
            "atom_table": values,
        }
        contacts = result.pop("contacts", {}).get("distance_contacts", [])
        result["nearby_residue_distance_A"] = {
            r["residue"]: r["min_distance_angstrom"] for r in contacts
        }
        if rows := result.get("allowed_edits"):
            headers = [
                "name",
                "site_1based",
                "atom_index",
                "fragment_smiles",
                "poses_passed",
                "median_added_to_YY1_A",
                "control",
            ]
            if all(r["operation"] == "attach" for r in rows):
                result["edit_columns"] = headers
                result["operation"] = "attach"
                result["allowed_edits"] = [
                    [r.get(k, r["atom_index"] + 1 if k == "site_1based" else None) for k in headers]
                    for r in rows
                ]
    if name == "edit_ligand" and "state" in result:
        state = result["state"]
        result = {**result, "state": {k: state[k] for k in ("remaining", "best") if k in state}}
        if "best" in state:
            result["state"]["best"] = best(state["best"])
        # Keep IDs, structures and diagnostics in proposal order. The preceding assistant
        # message already contains the full edit and rationale for each row.
        result["candidates"] = [
            {
                k: v
                for k, v in row.items()
                if k not in {"parent_smiles", "edit"}
                and (row["status"] != "pending" or k not in {"properties", "similarity"})
            }
            for row in result["candidates"]
        ]
        if repairs := state.get("failure_credit", {}).get("repairs"):
            result["repairs"] = repairs
    if name == "evaluate_candidate":
        result = {
            k: v
            for k, v in result.items()
            if k not in {"contacts", "failure_credit", "edit", "parent_smiles", "smiles"}
        }
        if "best" in result:
            result["best"] = best(result["best"])
    return result


def _invoke(service, name, params, schema):
    from jsonschema import Draft202012Validator
    from mcp.server.fastmcp.exceptions import ToolError

    if not isinstance(params, dict) or (
        schema is not None and not Draft202012Validator(schema).is_valid(params)
    ):
        return {"error": "Use only the current tool schema, permitted IDs and batch size."}
    if name == "edit_ligand":
        edits = params.get("edits", [])
        if isinstance(edits, list) and all(isinstance(e, dict) for e in edits):
            keys = {_edit_key(e) for e in edits}
            if len(keys) < len(edits):
                return {"error": "Use distinct site/operation/fragment combinations in this batch."}
        spec = (schema or {}).get("properties", {}).get("evidence_ids")
        if spec and sorted(params["evidence_ids"]) != sorted(spec["items"]["enum"]):
            return {"error": spec["description"]}
    try:
        result = asyncio.run(service.call_tool(name, params))
    except (ToolError, ValueError, TypeError):
        # The SDK exception can include user inputs or private local paths.
        return {"error": "MCP rejected this call. Check pending IDs, citations and budget."}
    # The tool may already have committed an edit or submission. An unreadable reply
    # is a terminal protocol error, never a reason to issue the operation again.
    try:
        if isinstance(result, tuple):
            _, result = result
        if isinstance(result, list):
            (block,) = result
            result = json.loads(
                block.text, object_pairs_hook=_unique_fields, parse_constant=_nonfinite
            )
        if not isinstance(result, dict):
            raise ModelError("invalid_tool_response")
        requested = params.get("candidate_id")
        if requested not in (None, "initial", "best") and (
            "error" not in result or "candidate_id" in result
        ):
            item = result["submitted"] if name == "submit_candidate" else result
            if not isinstance(item, dict) or item.get("candidate_id") != requested:
                raise ModelError("invalid_tool_response")
        compact = _compact(name, result)
        json.dumps(compact, ensure_ascii=False, allow_nan=False).encode()
        return compact
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError):
        raise ModelError("invalid_tool_response") from None


def _edit_key(edit):
    index = edit.get("atom_index")
    if isinstance(index, float) and index.is_integer():
        index = int(index)
    return json.dumps([edit.get("operation"), index, edit.get("fragment_smiles")])


def _unique_fields(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Repeated JSON field")
    return values


def _nonfinite(_):
    raise ValueError("A numeric argument must be finite")


def schema_digest(schema):
    """Bind an offered action to its exact parameter schema, including optional hints."""
    raw = json.dumps(
        schema, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def mcp_arguments_digest(name, values):
    """Match a model action to the arguments recorded after FastMCP applies defaults."""
    if "choice" in values:
        return schema_digest(values)
    defaults = {
        "edit_ligand": {"evidence_ids": [], "evidence_note": ""},
        "search_assay_evidence": {"limit": 5, "min_similarity": 0.4},
        "read_alphafold_db": {"start_residue": 1, "limit": 50},
    }
    params = {**defaults.get(name, {}), **values}
    if name == "edit_ligand":
        # JSON Schema integers may arrive as 3.0. FastMCP records the integer 3.
        params["edits"] = [dict(e, atom_index=int(e["atom_index"])) for e in params["edits"]]
        params["evidence_ids"] = list(map(int, params["evidence_ids"]))
    data = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(redact(data).encode()).hexdigest()


def _action_key(name, params):
    """Prose, field order and reordered edits cannot disguise a repeated failed action."""
    if name == "edit_ligand" and isinstance(params, dict):
        params = params.copy()
        edits = params.get("edits")
        if isinstance(edits, list) and all(isinstance(e, dict) for e in edits):
            params["edits"] = sorted(map(_edit_key, edits))
        if isinstance(params.get("evidence_ids"), list):
            params["evidence_ids"] = sorted(params["evidence_ids"], key=str)
        params.pop("evidence_note", None)
    return name, json.dumps(params, sort_keys=True)


def agent(
    service,
    instructions,
    request,
    *,
    submitted,
    usage,
    timeout,
    budget,
    model=MODEL,
    guard=None,
    tool_schemas=None,
    trace=None,
    turn_context=None,
    finish_tools=("submit_candidate", "submit_review"),
):
    """Use the existing per-task FastMCP registry in-process. No external tool discovery."""
    registry = asyncio.run(service.list_tools())
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or tool.name,
                "parameters": tool.inputSchema,
            },
        }
        for tool in registry
    ]
    if not tools:
        raise ModelError("empty_tool_set")
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": request}]
    usage.update(
        requests=0,
        turns=0,
        input_tokens=0,
        output_tokens=0,
        attempted_tool_calls=0,
        rejected_calls=0,
        cached_input_tokens=0,
    )
    deadline = time.monotonic() + timeout

    def remaining():
        if guard:
            guard()
        left = deadline - time.monotonic()
        if left <= 0:
            raise ModelError("codex_timeout")
        return min(left, 90)

    rejected = set()
    response_ids, call_ids = set(), set()
    with client() as connection:
        while not submitted():
            if usage["attempted_tool_calls"] >= budget:
                raise ModelError("tool_call_budget")
            if turn_context is not None:
                extra = turn_context(budget - usage["attempted_tool_calls"])
                if extra is not None:
                    messages.append({"role": "user", "content": json.dumps(extra, allow_nan=False)})
            offered = tools
            schemas = None
            if tool_schemas is not None:
                schemas = tool_schemas()
                offered = []
                for tool in tools:
                    fn = tool["function"]
                    if fn["name"] in schemas:
                        offered.append(
                            {
                                "type": "function",
                                "function": dict(fn, parameters=schemas[fn["name"]], strict=True),
                            }
                        )
                if not offered:
                    raise ModelError("empty_tool_set")
            allowed = [t["function"]["name"] for t in offered]
            timeout_left = remaining()
            usage["requests"] += 1
            event = {
                "turn": usage["requests"],
                "offered": allowed,
                "schemas_sha256": {
                    t["function"]["name"]: schema_digest(t["function"]["parameters"])
                    for t in offered
                },
            }
            try:
                response = complete(
                    connection,
                    messages,
                    model=model,
                    tools=offered,
                    tool_choice="required",
                    parallel_tool_calls=False,
                    timeout=timeout_left,
                )
                usage["turns"] += 1
                usage["resolved_model"] = response.model
                event.update(response_id=getattr(response, "id", None), model=response.model)
                if response.usage:
                    details = getattr(response.usage, "prompt_tokens_details", None)
                    tokens = dict(
                        input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                        cached_input_tokens=getattr(details, "cached_tokens", 0) or 0,
                    )
                    event.update(tokens)
                    for key, value in tokens.items():
                        usage[key] += value
                remaining()
                calls = response.choices[0].message.tool_calls
                if not calls:
                    raise ModelError("codex_no_submission")
                usage["attempted_tool_calls"] += len(calls)
                if len(calls) != 1:
                    raise ModelError("parallel_tool_calls")
                call = calls[0]
                if not event["response_id"] or not call.id:
                    raise ModelError("missing_tool_identity")
                if event["response_id"] in response_ids or call.id in call_ids:
                    raise ModelError("duplicate_tool_identity")
                response_ids.add(event["response_id"])
                call_ids.add(call.id)
                if (
                    call.type != "function"
                    or not call.function
                    or not isinstance(call.function.arguments, str)
                ):
                    raise ModelError("invalid_tool_response")
                name, raw = call.function.name, call.function.arguments
                event.update(
                    call_id=call.id,
                    tool=name,
                    arguments_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                )
                if name not in allowed:
                    raise ModelError("unregistered_tool")
                try:
                    params = json.loads(
                        raw, object_pairs_hook=_unique_fields, parse_constant=_nonfinite
                    )
                    # Protect UTF-8 tool logs as well as rejecting overflow such as 1e999.
                    json.dumps(params, allow_nan=False, ensure_ascii=False).encode()
                except (ValueError, RecursionError):
                    params = None
                key = _action_key(name, params)
                if key in rejected:
                    # Already billed for this reply. Do not repeat a rejected MCP operation.
                    usage["rejected_calls"] += 1
                    raise ModelError("repeated_tool_error")
                result = _invoke(service, name, params, schemas[name] if schemas else None)
                # A failed docking with a candidate ID is an actual observation, not a retry.
                failed = "error" in result and not (
                    name == "evaluate_candidate" and "candidate_id" in result
                )
                event["status"] = "rejected" if failed else "returned"
                committed = submitted()
                if committed != (not failed and name in finish_tools):
                    # A lost acknowledgment is ambiguous. Preserve the trace and stop here.
                    raise ModelError("invalid_tool_response")
                if failed:
                    usage["rejected_calls"] += 1
                    if len(rejected) >= 2:
                        raise ModelError("repeated_tool_error")
                    rejected.add(key)
                else:
                    if trace is not None:
                        event["mcp_arguments_sha256"] = mcp_arguments_digest(name, params)
                    rejected.clear()
                remaining()
                if committed:
                    return
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": call.id,
                                "function": {"name": name, "arguments": raw},
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            result, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                        ),
                    }
                )
            except ModelError as exc:
                event.update(status="failed", error=str(exc))
                raise
            finally:
                if trace is not None:
                    trace(event)
