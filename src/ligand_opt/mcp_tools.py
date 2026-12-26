"""An authenticated, loopback-only MCP facade over one molecular task."""

from __future__ import annotations

import hmac
import secrets
import socket
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

from . import bindingdb
from .evidence import ASSAY_TOOL
from .models import Edit
from .session import MolecularSession
from .target_references import REFERENCE_TOOLS

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

TOOL_NAMES = (
    "get_task_state", "inspect_ligand", "edit_ligand", "evaluate_candidate",
    "get_history", "review_failures", "submit_candidate", "inspect_contact_evidence",
    "inspect_pose_agreement", "check_candidate_assay", *REFERENCE_TOOLS, ASSAY_TOOL,
)


def enabled_tools(failure_credit: bool, references: dict | None = None,
                  has_assays: bool = False) -> list[str]:
    records = (references or {}).get("sources", {})
    return [name for name in TOOL_NAMES
            if (name != "review_failures" or failure_credit)
            and (name != ASSAY_TOOL or has_assays)
            and (name not in REFERENCE_TOOLS
                 or records.get(REFERENCE_TOOLS[name], {}).get("status") == "ok")]


def strict_mcp() -> FastMCP:
    """Check the same schema at both direct and loopback entry points before coercion."""
    from jsonschema import Draft202012Validator
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    class CheckedMCP(FastMCP):
        async def list_tools(self):
            tools = await super().list_tools()
            for tool in tools:
                tool.inputSchema = {**tool.inputSchema, "additionalProperties": False}
            return tools

        async def call_tool(self, name, arguments):
            tool = next((t for t in await self.list_tools() if t.name == name), None)
            if tool is None or not Draft202012Validator(tool.inputSchema).is_valid(arguments):
                raise ToolError("Use the registered tool name and its declared argument schema")
            return await super().call_tool(name, arguments)

    return CheckedMCP("ligand", stateless_http=True, json_response=True)


def create_mcp(session: MolecularSession) -> FastMCP:
    from mcp.types import ToolAnnotations

    server = strict_mcp()
    if session.experiment is not None:
        session.experiment.register(session, server)
        return server
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=read)
    def get_task_state() -> dict:
        """Read the task objective, constraints, initial/best candidates and remaining budget."""
        return session.tool("get_task_state", {})

    @server.tool(annotations=read)
    def inspect_ligand(candidate_id: str = "best") -> dict:
        """Inspect canonical atom indices, fragments and evaluation. Use a candidate ID,
        or the explicit aliases 'initial' and 'best' (default). Returned IDs are canonical.
        """
        return session.tool("inspect_ligand", {"candidate_id": candidate_id})

    @server.tool(annotations=read)
    def inspect_contact_evidence(candidate_id: str = "best") -> dict:
        """Compare nearby residues across the initial, reference (if supplied), and candidate poses."""
        return session.tool("inspect_contact_evidence", {"candidate_id": candidate_id})

    @server.tool(annotations=read)
    def inspect_pose_agreement(candidate_id: str = "best") -> dict:
        """Read RMSDs across saved docking poses for the same small molecule in the receptor frame."""
        return session.tool("inspect_pose_agreement", {"candidate_id": candidate_id})

    @server.tool(annotations=read)
    def check_candidate_assay(candidate_id: str = "best") -> dict:
        """Check this candidate against the frozen computational success criteria and baseline."""
        return session.tool("check_candidate_assay", {"candidate_id": candidate_id})

    def add_reference(name, description):
        def read_snapshot() -> dict:
            return session.tool(name, {})
        server.add_tool(read_snapshot, name=name, description=description, annotations=read)

    descriptions = {
        "pdb": "Read deposited target structure metadata, constructs and chain identifiers.",
        "uniprot": "Read the fixed target's UniProtKB record, sequence and annotated features.",
        "string": "Read organism-specific STRING associations and confidence for the target.",
        "bindingdb": bindingdb.DESCRIPTION,
        "uniref90": "Read UniRef90 clusters containing the fixed target accession.",
        "mmseqs2": "Read MMseqs2 target-to-reference local alignments, similarities and E-values.",
    }
    active = enabled_tools(session.task.codex.failure_credit, session.references,
                           bool(session.evidence.assays))
    if ASSAY_TOOL in active:
        @server.tool(annotations=read)
        def search_assay_evidence(
            candidate_id: str = "best",
            limit: Annotated[int, Field(ge=1, le=20)] = 5,
            min_similarity: Annotated[float, Field(ge=0, le=1)] = 0.4,
        ) -> dict:
            """Retrieve similar same-target training ligands by Morgan Tanimoto (limit 1-20).
            Cite the returned evidence_id for this parent, including when there are no hits.
            Each row belongs to a separate assay/endpoint context. Keep those contexts distinct.
            """
            return session.tool(ASSAY_TOOL, {"candidate_id": candidate_id, "limit": limit,
                                            "min_similarity": min_similarity})
    if "read_alphafold_db" in active:
        @server.tool(annotations=read)
        def read_alphafold_db(
            start_residue: Annotated[int, Field(ge=1)] = 1,
            limit: Annotated[int, Field(ge=1, le=100)] = 50,
        ) -> dict:
            """Read AlphaFold DB models and per-residue pLDDT for up to 100 residues."""
            return session.tool("read_alphafold_db", {"start_residue": start_residue, "limit": limit})

    for name, source in REFERENCE_TOOLS.items():
        if name in active and source in descriptions:
            add_reference(name, descriptions[source])

    @server.tool(annotations=write)
    def edit_ligand(parent_id: str, edits: list[Edit], evidence_ids: list[int] | None = None,
                    evidence_note: str = "") -> dict:
        """Create a batch of local edits of an evaluated parent. Each call consumes one edit
        step; each edit consumes proposal budget, even if invalid. Batch size must be at most
        candidates_per_step. Candidates are NOT docked yet: evaluate pending candidate IDs.
        Failure-aware mode stops the batch when pending candidates fill remaining docking slots;
        unattempted_edits reports how many requested edits were not executed or charged.
        Only reference and assay lookups return evidence_id. Leave evidence_ids empty if
        no lookups are available. Never cite task or inspection call numbers. Explain any
        citations in evidence_note. Required mode needs a target reference and parent assay
        search when available.
        """
        # A retried write may arrive through the loopback server without the SDK's
        # dynamic schema. Check the whole batch while holding the transaction lock.
        with session.lock:
            if session.method in {"codex", "rsi"}:
                from .chemistry import apply_edit
                from .harness_stages import action_menu

                parent = session.candidate(parent_id)
                if parent["status"] != "ok" or parent["candidate_id"] not in session.inspected:
                    raise ValueError("Inspect the evaluated parent before editing")
                if any(r["status"] == "pending" for r in session.records):
                    raise ValueError("Evaluate the pending batch before any new edits")
                budget = session.task.budget
                if not 1 <= len(edits) <= min(
                    budget.candidates_per_step,
                    budget.max_proposals - session.proposals,
                    budget.max_docking_evaluations - session.calls,
                ):
                    raise ValueError("Invalid edit batch size")
                # Panel sessions have a separately validated site and control menu.
                if hasattr(session,"validate_panel_edits"):
                    session.validate_panel_edits(parent_id, edits)
                    menu = None
                else:
                    menu=action_menu(session,parent)[0]
                products = set()
                for edit in edits:
                    if menu is not None and edit.fragment_smiles not in menu.get(
                        (edit.operation, edit.atom_index), ()
                    ):
                        raise ValueError("Edit is outside the current feasible action menu")
                    product = apply_edit(parent["smiles"], edit)
                    if product in products or product in session.seen:
                        raise ValueError("Repeated structure in autonomous edit batch")
                    products.add(product)
            return session.tool("edit_ligand", {
                "parent_id": parent_id, "edits": [edit.model_dump() for edit in edits],
                "evidence_ids": evidence_ids or [], "evidence_note": evidence_note,
            })

    @server.tool(annotations=write)
    def evaluate_candidate(candidate_id: str) -> dict:
        """Check constraints and docking budget, dock a pending candidate and return feedback.
        Autonomous sessions reject repeated evaluations. Failed docking still consumes budget.
        """
        with session.lock:
            if (session.method in {"codex", "rsi"}
                    and session.candidate(candidate_id)["status"] != "pending"):
                raise ValueError("Only a pending candidate can consume an autonomous action")
            return session.tool("evaluate_candidate", {"candidate_id": candidate_id})

    @server.tool(annotations=read)
    def review_failures() -> dict:
        """Review evidence-linked failure credit and repairs before the next edit.
        No docking or model calls; consumes one tool call. Diagnostics are not causal claims.
        """
        return session.tool("review_failures", {})

    @server.tool(annotations=read)
    def get_history(
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> dict:
        """Read a page of candidate evaluations, invalid edits and duplicates (limit <= 50)."""
        return session.tool("get_history", {"offset": offset, "limit": limit})

    @server.tool(annotations=write)
    def submit_candidate(candidate_id: str) -> dict:
        """Submit an already evaluated, feasible candidate and close the task. Submit the
        best feasible candidate even if no improvement was found; success is scored separately.
        Failure-aware mode rejects a worse candidate if a better feasible score is already known;
        no candidate is silently substituted. Correct the ID and explicitly submit again.
        A final text answer without this tool call is not a valid submission.
        """
        with session.lock:
            if session.method in {"codex", "rsi"}:
                if any(r["status"] == "pending" for r in session.records):
                    # Keep the rejected transition in the task ledger. The session owns
                    # the pending queue and forbids submission while it is nonempty.
                    return session.tool("submit_candidate", {"candidate_id": candidate_id})
                if not any(not r["is_initial"] and r["status"] == "ok" for r in session.records):
                    raise ValueError("An autonomous search needs a successfully evaluated edit")
                candidate = session.candidate(candidate_id)
                checks = session.checks.get(candidate["candidate_id"], {})
                geometry = all(
                    "distance_contacts" in (r.get("contacts") or {})
                    for r in (session.initial, candidate)
                )
                if "check_candidate_assay" not in checks or (
                    geometry and not 0 < checks.get("inspect_contact_evidence", 0) < checks["check_candidate_assay"]
                ):
                    raise ValueError("Complete contact (when available) and then assay checks")
                # Missing geometry cannot exempt a session from the search or assay gate.
                # The glue panel enforces its own remaining edits and control budget.
                if not hasattr(session, "panel_tools"):
                    from .harness_stages import search_tools

                    offered = search_tools(session, record=False)
                    if "submit_candidate" not in offered or candidate is not session.best:
                        raise ValueError("Search or final checks are incomplete")
            return session.tool("submit_candidate", {"candidate_id": candidate_id})

    if not session.task.codex.failure_credit:
        server.remove_tool("review_failures")
    return server


class BearerGuard:
    def __init__(self, app, token: str):
        self.app, self.expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            supplied = dict(scope.get("headers", [])).get(b"authorization", b"")
            if not hmac.compare_digest(supplied, self.expected):
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b"Unauthorized"})
                return
        await self.app(scope, receive, send)


@contextmanager
def serve_mcp(session: MolecularSession):
    with serve_tools(create_mcp(session), session.task.docking.timeout_seconds + 10) as endpoint:
        yield endpoint


@contextmanager
def serve_tools(service, stop_timeout: float = 15):
    """Host a task-specific MCP registry on a fresh authenticated loopback socket."""
    import uvicorn

    token = secrets.token_urlsafe(32)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    address = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
    app = BearerGuard(service.streamable_http_app(), token)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("MCP server did not start")
            time.sleep(0.02)
        yield address, token
    finally:
        server.should_exit = True
        thread.join(timeout=stop_timeout)
        sock.close()
        if thread.is_alive():
            raise RuntimeError("MCP server did not stop")
