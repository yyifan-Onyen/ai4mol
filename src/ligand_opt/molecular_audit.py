"""Read-only consistency checks for a staged molecular search and its saved worker records."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rdkit import Chem

from .assessments import candidate_assay
from .chemistry import apply_edit, canonical
from .evidence import ASSAY_TOOL
from .models import Edit, Task
from .openai_api import BASE_URL, IDENTITY, mcp_arguments_digest, schema_digest
from .report import _check_worker, build_report
from .target_references import REFERENCE_TOOLS
from .utils import sha256, source_sha256


def _lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _turns(folder, calls, summary):
    metadata = json.loads((folder / "codex_metadata.json").read_text())
    run = json.loads((folder / "codex_run.json").read_text())
    usage = summary["api_usage"]
    _require(
        all(metadata[k] == run[k] == value for k, value in IDENTITY.items())
        and metadata["base_url"] == BASE_URL
        and not metadata["shell_enabled"]
        and run["status"] == "completed"
        and run["error"] is None
        and run["attempted_tool_calls"] == usage["attempted_tool_calls"]
        and run["usage"] == usage
        and re.fullmatch(
            re.escape(IDENTITY["model"]) + r"(?:-\d{4}-\d\d-\d\d)?", usage["resolved_model"]
        ),
        "Inconsistent OpenAI model or usage",
    )
    if metadata["harness_version"] == "openai-mcp-1":
        _require(
            usage["requests"] == usage["turns"] == usage["attempted_tool_calls"] >= len(calls),
            "Missing tool attempts",
        )
        return None  # Older archives did not save per-turn response IDs.
    _require(
        metadata["harness_version"] == "openai-mcp-2" and metadata["staged_tools"],
        "Unsupported model trace format",
    )
    turns = _lines(folder / "model_turns.jsonl")
    if metadata.get("mcp_schema_digests"):
        _require(
            all(
                set(r["offered"]) == set(r.get("schemas_sha256", {}))
                and all(re.fullmatch("[a-f0-9]{64}", s) for s in r["schemas_sha256"].values())
                for r in turns
            ),
            "Missing offered tool schema",
        )
    linked = [r for r in turns if r["tool_index"] is not None]
    _require(
        len(turns) == usage["requests"] == usage["turns"] == usage["attempted_tool_calls"]
        and len(linked) == len(calls)
        and all(
            len({r.get(k) for r in turns if r.get(k)}) == len(turns)
            for k in ("call_id", "response_id")
        )
        and all(
            r["turn"] == i
            and re.fullmatch(r"[0-9a-f]{64}", r["arguments_sha256"])
            and (r["status"] == "rejected" or r["tool_index"] is not None)
            and r["model"] == usage["resolved_model"]
            and r["tool"] in r["offered"]
            and r["status"] in {"returned", "rejected"}
            for i, r in enumerate(turns, 1)
        )
        and all(
            r["tool_index"] == c["index"]
            and r["tool"] == c["tool"]
            and (r["status"] == "rejected") == (set(c["result"]) == {"error"})
            and (
                r["status"] == "rejected"
                or not metadata.get("mcp_argument_digests")
                or r.get("mcp_arguments_sha256") == mcp_arguments_digest(c["tool"], c["arguments"])
            )
            for r, c in zip(linked, calls, strict=True)
        )
        and all(
            sum(r[k] for r in turns) == usage[k]
            for k in ("input_tokens", "output_tokens", "cached_input_tokens")
        )
        and sum(r["status"] == "rejected" for r in turns) == usage["rejected_calls"],
        "Model turns do not match the tool ledger or token totals",
    )
    return len(turns)


def verified_pose(folder, cid, task, seed, record):
    _require(re.fullmatch(r"c[0-9]{4,}", cid), "Invalid candidate ID")
    _check_worker(folder, cid, task, seed, record["smiles"], record["score"])
    poses = list(Chem.SDMolSupplier(str(folder / cid / "best.sdf"), removeHs=True))
    _require(
        len(poses) == 1 and poses[0] is not None and Chem.MolToSmiles(poses[0]) == record["smiles"],
        f"Wrong pose identity for {cid}",
    )
    return poses[0]


def _advice_proof(folder, decisions, calls, records, policy):
    """Rebuild hints from the pre-call state. A matching edit alone proves no causal effect."""
    from .edit_policy import hints, rank
    from .harness_stages import candidate_menu, edit_request

    protocol = json.loads((folder / "protocol.json").read_text())
    task = Task.model_validate(protocol["task"])
    notes = [r for r in decisions if r["stage"] == "edit_advice"]
    turns = [t for t in _lines(folder / "model_turns.jsonl") if "edit_ligand" in t["offered"]]
    metadata = json.loads((folder / "codex_metadata.json").read_text())
    _require(
        metadata.get("edit_advice_sha256") == policy["sha256"]
        and metadata.get("mcp_schema_digests")
        and len(turns) == len(notes) > 0,
        "Missing or unbound advisory turn",
    )
    known = [records["c0000"]]
    matches = []
    batches = 0
    for turn, note in zip(turns, notes, strict=True):
        cid = note["parent_id"]
        parent = records[cid]
        count = note["batch_size"]
        _require(
            turn["turn"] == note["next_turn"]
            and turn["offered"] == ["edit_ligand"]
            and note["policy_sha256"] == policy["sha256"]
            and note["proposals_used"] == len(known) - 1
            and parent in known
            and 1 <= count <= task.budget.candidates_per_step,
            "Wrong pre-edit context",
        )
        menu, _ = candidate_menu(
            parent,
            known[0]["smiles"],
            task.constraints,
            known,
            {r["smiles"] for r in known if "smiles" in r},
        )
        tips = hints(rank(parent, known, menu, min(5, count + 2), policy, protocol["seed"]))
        schema = edit_request(cid, menu, count, note["citations"], tips)
        _require(
            note["suggestions"] == tips
            and note["schema_sha256"]
            == schema_digest(schema)
            == turn["schemas_sha256"]["edit_ligand"],
            "Suggested edits differ from the offered schema or frozen ranking",
        )
        if turn["status"] == "rejected":
            continue
        action = calls[turn["tool_index"] - 1]
        args = action["arguments"]
        _require(
            action["index"] == note["next_call"] == turn["tool_index"]
            and action["tool"] == "edit_ligand"
            and args["parent_id"] == cid
            and len(args["edits"]) == count
            and sorted(args.get("evidence_ids", [])) == sorted(note["citations"]),
            "Wrong tool call for advisory turn",
        )
        batches += 1
        for edit, child in zip(args["edits"], action["result"]["candidates"], strict=True):
            actual = {k: edit[k] for k in ("operation", "atom_index", "fragment_smiles")}
            _require(
                edit["fragment_smiles"] in menu.get((edit["operation"], edit["atom_index"]), ()),
                "Edit outside the advisory action menu",
            )
            position = next(
                (i for i, tip in enumerate(tips, 1) if all(tip[k] == v for k, v in actual.items())),
                None,
            )
            known.append(records[child["candidate_id"]])
            matches.append(
                dict(
                    turn=turn["turn"],
                    tool_index=action["index"],
                    parent=cid,
                    candidate=child["candidate_id"],
                    **actual,
                    hint_position=position,
                    hints=len(tips),
                    schema_sha256=note["schema_sha256"],
                )
            )
    _require(len(known) == len(records), "Unaccounted edit outside advisory turns")
    return dict(
        policy_sha256=policy["sha256"],
        offers=len(turns),
        batches=batches,
        matched=sum(row["hint_position"] is not None for row in matches),
        edits=matches,
    )


def _policy_proof(folder, decisions, calls, records, summary):
    """Bind frozen weights to the actual sequence, not just to a final score."""
    from .edit_policy import features, load_policy, sites

    freeze = [r for r in decisions if r["stage"] == "freeze_policy"]
    if not freeze and summary["method"] != "rsi" and not (folder / "edit_policy.json").exists():
        if summary["method"] == "codex":
            metadata = json.loads((folder / "codex_metadata.json").read_text())
            _require(
                not metadata.get("edit_advice_sha256")
                and not any(r["stage"] == "edit_advice" for r in decisions),
                "Missing advisory policy",
            )
        return
    policy = load_policy(folder / "edit_policy.json")
    key = policy["sha256"]
    _require(len(freeze) == 1 and freeze[0]["sha256"] == key, "Missing frozen policy")
    if summary["method"] == "codex":
        _require(
            freeze[0]["mode"] == "advice_only"
            and all(r["policy_sha256"] == key for r in decisions if r["stage"] == "edit_advice"),
            "Unbound policy suggestion",
        )
        return _advice_proof(folder, decisions, calls, records, policy)
    _require(
        summary["method"] == "rsi"
        and summary["tool_caller"] == "local_mcp"
        and not summary["api_usage"]["requests"]
        and decisions[0] == freeze[0]
        and freeze[0]["generation"] == policy["generation"]
        and freeze[0]["mode"] in {"experience", "frozen"},
        "Wrong policy attribution",
    )
    choices = [r for r in decisions if r["stage"] == "rank_edits"]
    actions = [c for c in calls if c["tool"] == "edit_ligand"]
    _require(len(choices) == len(actions), "Missing ranked edit")
    for choice, action in zip(choices, actions, strict=True):
        args = action["arguments"]
        _require(
            choice["next_call"] == action["index"]
            and choice["policy_sha256"] == key
            and choice["parent_id"] == args["parent_id"],
            "Wrong ranking source",
        )
        table = sites(records[args["parent_id"]])
        for i, (pick, edit) in enumerate(zip(choice["choices"], args["edits"], strict=True)):
            f = features(table[edit["atom_index"]], edit["operation"], edit["fragment_smiles"])
            _require(
                all(pick[k] == edit[k] for k in ("operation", "atom_index", "fragment_smiles"))
                and tuple(pick["features"]) == f
                and pick["exploration"] == (i == 1 and freeze[0]["mode"] == "experience")
                and pick["memory"] == round(sum(policy["weights"][k] for k in f), 8),
                "Inconsistent policy edit or feedback",
            )


def audit_search(folder: Path, assays: Path | None = None):
    """Check explicit, serial edit/evaluate/submit runs. Never send an API or docking request."""
    report = build_report(folder, assays)
    protocol = json.loads((folder / "protocol.json").read_text())
    _require(
        source_sha256(folder / "source_snapshot") == protocol["source_sha256"],
        "Saved source code differs from the frozen search protocol",
    )
    task = Task.model_validate(protocol["task"])
    summary = json.loads((folder / "summary.json").read_text())
    calls = _lines(folder / "tool_calls.jsonl")
    rows = _lines(folder / "trajectory.jsonl")
    decisions = _lines(folder / "decisions.jsonl")
    baseline, selected = report["baseline"], report["selected"]
    initial = rows[0]
    _require(
        initial["candidate_id"] == baseline == "c0000"
        and initial["is_initial"]
        and initial["smiles"] == canonical(task.initial_ligand.smiles)
        and initial["score"] == summary["initial_score"],
        "Wrong starting ligand",
    )
    _require(
        calls
        and calls[0]["tool"] == "get_task_state"
        and calls[-1]["tool"] == "submit_candidate"
        and decisions[-1]["stage"] == "final_selection"
        and decisions[-1]["candidate_id"] == selected,
        "No confirmed submission",
    )
    records = {r["candidate_id"]: r for r in rows}
    advice = _policy_proof(folder, decisions, calls, records, summary)
    proposed = {r["candidate_id"]: r for r in decisions if r["stage"] == "proposal"}
    reads, pending, inspected, evaluated = {}, set(), set(), {baseline}
    proposals, checks = set(), {}
    for call in calls:
        name, args, result = call["tool"], call["arguments"], call["result"]
        if set(result) == {"error"}:
            continue
        if name in {"edit_ligand", "evaluate_candidate"}:
            checks.clear()
        if name in REFERENCE_TOOLS or name == ASSAY_TOOL:
            _require(result["evidence_id"] == call["index"], "Evidence index mismatch")
            reads[call["index"]] = call
        elif name == "inspect_ligand":
            inspected.add(result["candidate_id"])
        elif name == "edit_ligand":
            parent = args["parent_id"]
            _require(
                not pending and parent in evaluated and parent in inspected,
                "Missing parent inspection or pending evaluations",
            )
            citations = args.get("evidence_ids", [])
            _require(
                all(
                    i in reads and reads[i]["result"].get("candidate_id", parent) == parent
                    for i in citations
                )
                and (not citations or args["evidence_note"].strip()),
                "Wrong parent or missing evidence",
            )
            if task.codex.evidence_mode == "required":
                tools = {reads[i]["tool"] for i in citations}
                _require(
                    (not protocol["evidence"]["reference_tools"] or tools & REFERENCE_TOOLS.keys())
                    and (not protocol["evidence"]["assays"] or ASSAY_TOOL in tools),
                    "Required citations missing",
                )
            for value, row in zip(args["edits"], result["candidates"], strict=True):
                cid = row["candidate_id"]
                _require(
                    cid not in proposals
                    and cid != baseline
                    and cid in proposed
                    and row["edit"] == proposed[cid]["edit"] == records[cid]["edit"] == value
                    and proposed[cid]["parent_id"] == records[cid]["parent_id"] == parent
                    and records[cid]["evidence_ids"] == citations
                    and [r["evidence_id"] for r in proposed[cid]["evidence"]] == citations,
                    "Inconsistent edit or citations",
                )
                proposals.add(cid)
                if row["status"] != "invalid_edit":
                    smi = apply_edit(records[parent]["smiles"], Edit.model_validate(value))
                    _require(smi == row["smiles"] == records[cid]["smiles"], "Wrong edit product")
                if row["status"] == "pending":
                    pending.add(cid)
        elif name == "evaluate_candidate":
            cid = args["candidate_id"]
            _require(
                cid in pending
                and result["candidate_id"] == cid
                and records[cid]["status"] == result["status"]
                and records[cid]["smiles"] == result["smiles"]
                and records[cid].get("score") == result.get("score"),
                "Repeated or inconsistent evaluation",
            )
            pending.remove(cid)
            if result["status"] == "ok":
                evaluated.add(cid)
        elif name in {"inspect_contact_evidence", "check_candidate_assay"}:
            _require(
                not pending and args["candidate_id"] == result["candidate_id"] == selected,
                "Final diagnostic for wrong candidate",
            )
            checks[name] = call["index"]
            if name == "check_candidate_assay":
                _require(
                    result == candidate_assay(task, initial, records[selected]),
                    "Inconsistent threshold check",
                )
        elif name == "submit_candidate":
            submission = result["submitted"]
            _require(
                call is calls[-1]
                and not pending
                and selected in evaluated
                and args["candidate_id"] == submission["candidate_id"] == selected
                and submission["smiles"] == records[selected]["smiles"] == summary["best_smiles"]
                and submission["score"] == records[selected]["score"] == summary["best_score"]
                and submission["feasible"],
                "Invalid explicit submission",
            )

    _require(
        checks == decisions[-1]["checks"]
        and "check_candidate_assay" in checks
        and (
            any(
                "distance_contacts" not in (r.get("contacts") or {})
                for r in (initial, records[selected])
            )
            or checks.get("inspect_contact_evidence", len(calls)) < checks["check_candidate_assay"]
        )
        and not pending
        and selected in evaluated
        and evaluated - {baseline}
        and proposals == set(proposed) == set(records) - {baseline}
        and len(proposals) == summary["proposals"]
        and len(evaluated) == summary["successful_dockings"]
        and summary["operations"]["cached_evaluations"] == 0,
        "Incomplete evaluation, diagnostics or proposal ledger",
    )
    if task.codex.failure_credit:
        _require(
            records[selected]["score"]
            == min(records[c]["score"] for c in evaluated if records[c]["feasible"]),
            "Submitted score is worse than the best feasible evaluation",
        )
    for cid in evaluated:
        verified_pose(folder / "candidates", cid, protocol["task"], report["seed"], records[cid])
    _require(
        sha256(folder / "best_ligand.sdf") == sha256(folder / "candidates" / selected / "best.sdf"),
        "Wrong selected pose",
    )
    turns = _turns(folder, calls, summary) if summary["method"] == "codex" else None
    if report["review"] and "trials" in report["review"]:
        for i, trial in enumerate(report["review"]["trials"], 1):
            path = folder / "review" / f"trial_{i}"
            results = json.loads((path / "review.json").read_text())["results"]
            for cid, record in results.items():
                verified_pose(path, cid, protocol["task"], trial["seed"], record)
    elif report["review"]:
        review = json.loads((folder / "review/review.json").read_text())
        freeze = next(d for d in decisions if d["stage"] == "freeze_review")
        _require(
            freeze["review_seed"] == review["seed"]
            and freeze["review_exhaustiveness"] == review["exhaustiveness"]
            and set(review["results"]) == {baseline, selected},
            "Wrong review protocol",
        )
        task.docking.exhaustiveness = review["exhaustiveness"]
        for cid, row in review["results"].items():
            verified_pose(folder / "review", cid, task.model_dump(mode="json"), review["seed"], row)
    return dict(
        task_id=task.task_id,
        method=summary["method"],
        calls=len(calls),
        verified_model_turns=turns,
        proposals=len(proposals),
        evaluated=sorted(evaluated),
        submitted=selected,
        checks=checks,
        tool_errors=summary["tool_errors"],
        tool_calls_sha256=sha256(folder / "tool_calls.jsonl"),
        summary_sha256=sha256(folder / "summary.json"),
        **({"advice": advice} if advice else {}),
    )
