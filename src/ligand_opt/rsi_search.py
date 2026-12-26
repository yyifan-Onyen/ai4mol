"""Run a frozen, local decision policy through the molecular FastMCP service."""

from __future__ import annotations

import asyncio
from pathlib import Path

from . import replicates
from .docking import dock, pocket_context
from .edit_policy import make_policy, rank, validate_policy
from .harness_stages import search_tools
from .mcp_tools import create_mcp
from .openai_api import _invoke
from .session import MolecularSession
from .utils import write_json


def menu_from_schema(spec):
    options = {}
    for branch in spec["items"]["anyOf"]:
        keys = branch["properties"]
        (op,) = keys["operation"]["enum"]
        for i in keys["atom_index"]["enum"]:
            options[op, i] = keys["fragment_smiles"]["enum"]
    return options


def decide(session, policy, offered, explore):
    """Select a permitted transition with no access to review or historical answer files."""
    name = next(iter(offered))
    fields = offered[name]["properties"]
    if name == "edit_ligand":
        (parent_id,) = fields["parent_id"]["enum"]
        if parent_id not in session.inspected:
            raise ValueError("The current parent has not been inspected")
        spec = fields["edits"]
        picked = rank(
            session.candidate(parent_id),
            session.records,
            menu_from_schema(spec),
            spec["minItems"],
            policy,
            session.seed,
            explore=explore,
        )
        edits = []
        for row in picked:
            note = "exploration" if row["exploration"] else "local rank"
            rationale = (
                f"{note} for {parent_id}, nearest atom {row['distance']:.3f} A, "
                f"prior {row['prior']:+.3f}, learned contribution {row['memory']:+.3f}"
            )
            edits.append(
                dict(
                    operation=row["operation"],
                    atom_index=row["atom_index"],
                    fragment_smiles=row["fragment_smiles"],
                    rationale=rationale,
                )
            )
        params = dict(parent_id=parent_id, edits=edits)
        if "evidence_ids" in fields:
            params.update(
                evidence_ids=fields["evidence_ids"]["items"]["enum"],
                evidence_note="Records checked for provenance only. No experimental "
                "measurement is used by this geometry policy.",
            )
        session.decision(
            "rank_edits",
            parent_id=parent_id,
            policy_sha256=policy["sha256"],
            next_call=session.tool_calls + 1,
            choices=picked,
        )
        return name, params
    return name, {k: v["enum"][0] for k, v in fields.items()}


def drive(session, policy, *, explore=False):
    service = create_mcp(session)
    registry = {tool.name for tool in asyncio.run(service.list_tools())}
    while session.submitted is None:
        offered = search_tools(session)
        if not offered or not set(offered) <= registry:
            raise ValueError("Invalid stage or missing MCP tool")
        name, params = decide(session, policy, offered, explore)
        result = _invoke(service, name, params, offered[name])
        if "error" in result and "candidate_id" not in result:
            raise ValueError(f"Rejected local MCP action: {name}")


def run_local(
    task, output: Path, seed=2026, *, policy=None, review=False, explore=False, dock_fn=None
):
    """Apply immutable weights. Only the separate experience compiler creates successors."""
    policy = validate_policy(policy if policy is not None else make_policy("0" * 64))
    frozen = replicates.plan(seed, task.docking.exhaustiveness) if review else None
    session = MolecularSession(
        task, output, "rsi", seed, dock_fn or dock, pocket_context, review_plan=frozen
    )
    write_json(session.output / "edit_policy.json", policy)
    session.decision(
        "freeze_policy",
        sha256=policy["sha256"],
        generation=policy["generation"],
        mode="experience" if explore else "frozen",
        review=frozen,
    )
    try:
        session.initialize()
        drive(session, policy, explore=explore)
    except Exception as exc:
        return session.finish("failed", "execution_error", exc)
    result = session.finish("completed", "submitted")
    if review:
        count = replicates.verify_pairs(session.output, frozen, dock_fn=dock_fn)
        result = {
            **result,
            "review": {
                "path": str(session.output / "review" / "review.json"),
                "docking_calls": count,
            },
        }
    return result
