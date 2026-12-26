"""Action menu with a local RDKit dry run. Only the session can commit or score proposals."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import Descriptors

from .chemistry import FRAGMENTS, apply_edit, assess, atom_table, molecule, scaffold_query
from .evidence import ASSAY_TOOL
from .harness_feedback import remaining
from .models import Constraints, Edit
from .openai_api import ModelError, schema_digest


def arguments(**properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def ids(*values):
    return {"type": "string", "enum": list(values)}


def candidate_tool(name, *values):
    return {name: arguments(candidate_id=ids(*values))}


def edit_options(options, count):
    """Group indices with identical choices while keeping operation and fragment paired."""
    grouped = defaultdict(list)
    for (op, index), fragments in options.items():
        if fragments:
            grouped[op, tuple(fragments)].append(index)
    items = [
        arguments(
            operation=ids(op),
            atom_index={"type": "integer", "enum": indices},
            fragment_smiles=ids(*fragments),
            rationale={"type": "string", "pattern": r"\S"},
        )
        for (op, fragments), indices in grouped.items()
    ]
    return {"type": "array", "minItems": count, "maxItems": count, "items": {"anyOf": items}}


def _sites(smiles, core):
    mol = molecule(smiles)
    neutral = ("C", "N", "O", "F", "Cl", "Br", "S")
    capacity = {e: max(Chem.GetPeriodicTable().GetValenceList(e)) for e in neutral}
    menu = {}
    for atom in atom_table(smiles):
        idx = atom["index"]
        if atom["hydrogens"]:
            menu["attach", idx] = FRAGMENTS
        if idx in core:
            continue
        if atom["degree"] == 1:
            menu["remove_terminal", idx] = ("",)
        elements = ("C", "N") if atom["aromatic"] else neutral
        # replace_atom installs a neutral atom and keeps the existing bonds.
        order = sum(b.GetBondTypeAsDouble() for b in mol.GetAtomWithIdx(idx).GetBonds())
        menu["replace_atom", idx] = [
            e for e in elements if e != atom["element"] and capacity[e] >= order
        ]
    return menu


_HETERO_HALOGEN = Chem.MolFromSmarts("[#7,#8]-[#9,#17,#35]")


def unassigned_stereo(mol):
    """Count unknown stereoelements, including coupled ring centres and E/Z bonds."""
    return sum(
        info.specified != Chem.StereoSpecified.Specified
        for info in Chem.FindPotentialStereo(Chem.Mol(mol))
    )


@lru_cache(maxsize=64)
def _preview(smiles, core):
    """Cache only structure transforms. Scores and run-specific state are never cached here."""
    parent = molecule(smiles)
    old_flags = len(parent.GetSubstructMatches(_HETERO_HALOGEN))
    unknown = unassigned_stereo(parent)
    items = []
    for (operation, index), fragments in _sites(smiles, core).items():
        for fragment in fragments:
            edit = Edit(
                operation=operation,
                atom_index=index,
                fragment_smiles=fragment,
                rationale="RDKit dry run",
            )
            try:
                product = apply_edit(smiles, edit)
                # Proposal preference only. Never reinterpret an archived molecule or score.
                mol = molecule(product)
                flagged = len(mol.GetSubstructMatches(_HETERO_HALOGEN)) > old_flags
                mass = Descriptors.MolWt(mol)
                ambiguous = unassigned_stereo(mol) > unknown
            except (ValueError, RuntimeError):
                product, flagged, mass, ambiguous = None, False, None, False
            items.append((operation, index, fragment, product, flagged, mass, ambiguous))
    return tuple(items)


@lru_cache(maxsize=4096)
def _constraint_failure(product, initial, constraints):
    """Cache deterministic constraint checks only, separately from the docking ledger."""
    try:
        violations = assess(product, initial, Constraints.model_validate_json(constraints))[
            "violations"
        ]
        return violations[0] if violations else None
    except (RuntimeError, ValueError):
        return "invalid_properties"


def action_menu(session, parent):
    return candidate_menu(
        parent, session.initial_smiles, session.task.constraints, session.records, session.seen
    )


def candidate_menu(parent, initial, constraints, records, prior):
    """One action per canonical product, including symmetry and reversions to earlier parents."""
    tried = {
        (e["operation"], e["atom_index"], e["fragment_smiles"])
        for r in records
        if r.get("parent_id") == parent["candidate_id"] and (e := r.get("edit"))
    }
    seen = set(prior)
    menu, counts = defaultdict(list), Counter()
    matches = molecule(parent["smiles"]).GetSubstructMatches(
        scaffold_query(constraints), useChirality=True
    )
    core = tuple(sorted({i for match in matches for i in match}))
    cap = constraints.max_mw
    settings = constraints.model_dump_json()
    for op, index, fragment, product, flagged, mass, ambiguous in _preview(parent["smiles"], core):
        counts["considered"] += 1
        if (op, index, fragment) in tried:
            counts["tried"] += 1
        elif product is None:
            counts["invalid"] += 1
        elif product in seen:
            counts["duplicate"] += 1
        elif flagged:
            counts["new_hetero_halogen"] += 1
        elif ambiguous:
            counts["new_unspecified_stereo"] += 1
        elif mass > cap:
            counts["over_max_mw"] += 1
        elif failure := _constraint_failure(product, initial, settings):
            counts[failure] += 1
        else:
            menu[op, index].append(fragment)
            counts["available"] += 1
        if product is not None:
            seen.add(product)
    return dict(menu), dict(counts)


def _options(session, parent):
    return action_menu(session, parent)[0]


def _evidence(session, cid):
    evidence = session.evidence
    target = [i for i, r in evidence.reads.items() if r["tool"] in evidence.tools]
    assay = [i for i, r in evidence.reads.items() if r.get("candidate_id") == cid]
    if evidence.tools and not target:
        preferred = [n for n in evidence.tools if n in {"read_pdb_entry", "read_uniprot_record"}]
        # The MCP defaults also provide a valid first page for AlphaFold DB.
        return {n: arguments() for n in preferred or evidence.tools}, []
    if evidence.assays and not assay:
        return candidate_tool(ASSAY_TOOL, cid), []
    return {}, target[:1] + assay[:1]


def edit_request(cid, options, count, citations, advice=None):
    """Render the same constrained action menu for a live turn and its independent audit."""
    params = dict(parent_id=ids(cid), edits=edit_options(options, count))
    if advice:
        params["edits"]["description"] = (
            "Optional local edit ranking based on geometry and any frozen search feedback. "
            "These are not measurements. Use structural evidence to choose your own edits. "
            + json.dumps(advice, separators=(",", ":"))
        )
    if citations:
        params.update(
            evidence_ids={
                "type": "array",
                "items": {"type": "integer", "enum": citations},
                "minItems": len(citations),
                "maxItems": len(citations),
                "description": f"Cite exactly {citations}, each ID once, for {cid}.",
            },
            evidence_note={"type": "string", "pattern": r"\S"},
        )
    return arguments(**params)


def search_tools(session, *, record=True):
    """Offer one bounded transition at a time, re-reading state after every call."""
    initial_turn = not session.tool_counts["get_task_state"]
    pending = [r["candidate_id"] for r in session.records if r["status"] == "pending"]
    best = session.best
    cid = best["candidate_id"]
    left = remaining(session)
    # Leave room for the final contact check (if available), assay and explicit submission.
    geometry = all(
        "distance_contacts" in (r.get("contacts") or {}) for r in (session.initial, best)
    )
    # A newly evaluated leader can supply geometry even if the current one lacks it.
    reserve = 2 + int("distance_contacts" in (session.initial.get("contacts") or {}))
    calls = min(
        left["tool_calls"],
        session.task.codex.max_tool_calls - session.api_usage.get("attempted_tool_calls", 0),
    )
    if pending:
        if calls < len(pending) + reserve:
            raise ModelError("tool_call_budget")
        return candidate_tool("evaluate_candidate", *pending)
    can_edit = min(left["edit_batches"], left["proposals"], left["docking_evaluations"]) > 0
    if not can_edit and not session.proposals:
        raise ModelError("no_edit_budget")
    parent = best
    options = statistics = None
    if can_edit and session.proposals and not initial_turn:
        options, statistics = action_menu(session, best)
        if not options:
            # A blocked leader is not an exhausted search. Only fall back to a scored,
            # feasible parent. Keep the global leader unchanged for the final decision.
            other = sorted(
                (
                    r
                    for r in session.records
                    if r is not best and r["status"] == "ok" and r["feasible"]
                ),
                key=lambda r: (r["score"], r["candidate_id"]),
            )
            for alt in other:
                choices, counts = action_menu(session, alt)
                if choices:
                    parent, options, statistics = alt, choices, counts
                    cid = parent["candidate_id"]
                    break
            else:
                can_edit = False
                if record:
                    session.decision("exhausted_menus", parents_checked=len(other) + 1)
    need_read, citations = _evidence(session, cid)
    reads = int(bool(need_read))
    if need_read and ASSAY_TOOL not in need_read and session.evidence.assays:
        reads += 1  # The target reference and the assay lookup are separate MCP calls.
    minimum = reserve + 2 + int(cid not in session.inspected) + reads + int(initial_turn)
    if can_edit and not session.proposals and calls < minimum:
        raise ModelError("tool_call_budget")
    if initial_turn:
        if not session.proposals:
            menu, statistics = action_menu(session, best)
            if not menu:
                if record:
                    session.decision("empty_action_menu", parent_id=cid, **statistics)
                raise ModelError("no_feasible_edit")
        return {"get_task_state": arguments()}
    if can_edit and calls >= minimum:
        if cid not in session.inspected:
            return candidate_tool("inspect_ligand", cid)
        if need_read:
            return need_read
        if options is None:
            options, statistics = action_menu(session, parent)
        if record:
            if parent is not best:
                session.decision(
                    "fallback_parent",
                    leader=best["candidate_id"],
                    parent_id=cid,
                    reason="leader_menu_exhausted",
                )
            session.decision("action_menu", parent_id=cid, **statistics)
        count = min(
            session.task.budget.candidates_per_step,
            left["proposals"],
            left["docking_evaluations"],
            calls - reserve - 1,
            sum(map(len, options.values())),
        )
        if count:
            advice = None
            if policy := getattr(session, "edit_policy", None):
                from .edit_policy import hints, rank

                advice = hints(
                    rank(parent, session.records, options, min(5, count + 2), policy, session.seed)
                )
            schema = edit_request(cid, options, count, citations, advice)
            if record and advice:
                session.decision(
                    "edit_advice",
                    parent_id=cid,
                    policy_sha256=policy["sha256"],
                    suggestions=advice,
                    next_turn=session.api_usage.get("requests", 0) + 1,
                    next_call=session.tool_calls + 1,
                    batch_size=count,
                    citations=citations,
                    schema_sha256=schema_digest(schema),
                )
            return {"edit_ligand": schema}
    cid = best["candidate_id"]
    if session.evidence.mode == "required" and not session.evidence.reads:
        return _evidence(session, cid)[0]
    if not any(not r["is_initial"] and r["status"] == "ok" for r in session.records):
        raise ModelError("no_evaluated_edit")
    if not best.get("feasible"):
        raise ModelError("no_feasible_candidate")
    checks = session.checks.get(cid, {})
    if geometry and "inspect_contact_evidence" not in checks:
        return candidate_tool("inspect_contact_evidence", cid)
    if "check_candidate_assay" not in checks or (
        geometry and checks["check_candidate_assay"] <= checks["inspect_contact_evidence"]
    ):
        return candidate_tool("check_candidate_assay", cid)
    return candidate_tool("submit_candidate", cid)
