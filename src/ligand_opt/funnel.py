"""A bounded pool of local edits, diversity filtering and a pre-submission comparison."""

from __future__ import annotations

import math
from collections import Counter

from rdkit import DataStructs

from .chemistry import FINGERPRINT, FRAGMENTS, molecule
from .models import Edit
from .utils import write_json

CAP = 64
BATCH = 16
FINALISTS = 3
RULE = "diverse-pool-v1"
ITERATIVE = "iterative-pool-v1"


def plan(seed: int, dockings: int, method: str = "funnel") -> dict:
    frozen = dict(
        rule=RULE,
        proposal_cap=CAP,
        shortlist_cap=dockings - 1,
        finalist_cap=min(FINALISTS, dockings - 1),
        selection_seed=seed + 4,
    )

    if method == "iterative":
        n = dockings - 1
        first = (n + 1) // 2
        second = (5 * (n - first) + 4) // 8
        frozen.update(
            rule=ITERATIVE, edit_caps=[32, 20, 12], dock_caps=[first, second, n - first - second]
        )
    return frozen


def edits(smiles: str) -> list[Edit]:
    """Rotate fragments across sites so the proposed pool is not one fragment sweep."""
    sites = [
        a.GetIdx()
        for a in molecule(smiles).GetAtoms()
        if a.GetSymbol() == "C" and a.GetTotalNumHs() > 0
    ]
    choices = []
    for sweep in range(len(FRAGMENTS)):
        for pos, site in enumerate(sites):
            choices.append(
                Edit(
                    operation="attach",
                    atom_index=site,
                    fragment_smiles=FRAGMENTS[(sweep + pos) % len(FRAGMENTS)],
                    rationale="Sample a distinct site and fragment before shortlisting.",
                )
            )
            if len(choices) == CAP:
                return choices
    return choices


def shortlist(pool: list[dict], limit: int) -> list[str]:
    """Prioritize unrepresented sites and fragments, then maximize minimum fingerprint distance."""
    todo = {r["candidate_id"]: r for r in pool}
    fps = {k: FINGERPRINT.GetFingerprint(molecule(r["smiles"])) for k, r in todo.items()}
    sites, fragments, selected = set(), set(), []
    nearest = dict.fromkeys(todo, 0.0)

    def priority(k):
        row = todo[k]
        edit = row["edit"]
        return (
            int(edit["atom_index"] in sites) + int(edit["fragment_smiles"] in fragments),
            nearest[k],
            -row["similarity"],
            k,
        )

    while todo and len(selected) < limit:
        key = min(todo, key=priority)
        selected.append(key)
        edit = todo.pop(key)["edit"]
        sites.add(edit["atom_index"])
        fragments.add(edit["fragment_smiles"])
        for k in todo:
            nearest[k] = max(nearest[k], DataStructs.TanimotoSimilarity(fps[key], fps[k]))
    return selected


def finalists(plan, primary, baseline, threshold):
    qualifying = [
        cid for cid, score in primary.items() if score is not None and baseline - score >= threshold
    ]
    return sorted(qualifying, key=lambda cid: (primary[cid], cid))[: plan["finalist_cap"]]


def decision(plan, records, ids, extra, threshold, rounds=None):
    """Pure decision function. No post-submission data can enter selection."""
    base = records["c0000"]["score"]
    primary = {
        cid: records[cid].get("score") if records[cid]["status"] == "ok" else None for cid in ids
    }
    final = finalists(plan, primary, base, threshold)
    if set(extra) != ({"c0000", *final} if final else set()):
        raise ValueError("Incomplete or unexpected finalist comparison")
    gains = {cid: min(base - primary[cid], extra["c0000"] - extra[cid]) for cid in final}
    qualified = [cid for cid in final if gains[cid] >= threshold]
    chosen = min(qualified, key=lambda c: (-gains[c], primary[c], c), default="c0000")
    proposals = [r for cid, r in records.items() if cid != "c0000"]
    counts = Counter(r["status"] for r in proposals)
    if set(counts) - {
        "invalid_edit",
        "duplicate",
        "constraint_failed",
        "not_shortlisted",
        "ok",
        "failed",
    }:
        raise ValueError("Unresolved candidate pool")
    return dict(
        **plan,
        proposed=len(proposals),
        invalid=counts["invalid_edit"],
        duplicates=counts["duplicate"],
        constraints=counts["constraint_failed"],
        eligible=len(ids) + counts["not_shortlisted"],
        sites=len({(records[c]["parent_id"], records[c]["edit"]["atom_index"]) for c in ids}),
        **({"rounds": rounds} if rounds is not None else {}),
        fragments=len({records[c]["edit"]["fragment_smiles"] for c in ids}),
        shortlist=[dict(id=k, score=v) for k, v in primary.items()],
        selection_baseline=extra.get("c0000"),
        selection_dockings=len(extra),
        finalists=[dict(id=k, score=extra[k]) for k in final],
        chosen=chosen,
    )


def search(session, advance):
    """Generate, filter, shortlist, dock, compare finalists, then lock one choice."""
    session.tool("get_task_state", {})
    parent = session.tool("inspect_ligand", {"candidate_id": "initial"})
    if not parent.get("feasible"):
        raise ValueError("Cannot compare against an infeasible starting molecule")
    frozen = session.selection_plan
    rounds = None
    if frozen["rule"] == ITERATIVE:
        from .rounds import run_rounds

        ids, rounds = run_rounds(session, advance)
    else:
        ids = single_pool(session, advance, parent, frozen)
    for r in session.records:
        if r["status"] == "pending":
            r["status"] = "not_shortlisted"
            session.event(r)
    records = {r["candidate_id"]: r for r in session.records}
    primary = {
        cid: records[cid]["score"] if records[cid]["status"] == "ok" else None for cid in ids
    }
    if ids and all(v is None for v in primary.values()):
        raise RuntimeError("All shortlisted dockings failed")
    threshold = session.task.min_improvement
    final = finalists(frozen, primary, parent["score"], threshold)
    session.decision(
        "finalists", selected=final, seed=frozen["selection_seed"], threshold=threshold
    )
    advance("selection")
    extra = {}
    if final:
        # Keep the additional baseline and all selection poses out of the search and review folders.
        for cid in ["c0000", *final]:
            result = session.dock(
                records[cid]["smiles"],
                session.task,
                session.output / "selection" / cid,
                frozen["selection_seed"],
            )
            if result["status"] != "ok" or not math.isfinite(result["score"]):
                raise RuntimeError(f"Finalist comparison failed for {cid}")
            extra[cid] = result["score"]
    outcome = decision(frozen, records, ids, extra, threshold, rounds)
    write_json(session.output / "funnel.json", outcome)
    session.funnel = outcome
    session.decision(
        "lock_selection",
        candidate_id=outcome["chosen"],
        scores=extra,
        rule="Require both gains at cutoff. Maximize the lower gain, then initial gain, then lowest ID.",
    )
    return outcome["chosen"]


def single_pool(session, advance, parent, frozen):
    advance("pool")
    choices = edits(parent["smiles"])
    for i in range(0, len(choices), BATCH):
        batch = session.tool(
            "edit_ligand",
            dict(
                parent_id=parent["candidate_id"],
                edits=[edit.model_dump() for edit in choices[i : i + BATCH]],
            ),
        )
        if batch["unattempted_edits"]:
            raise RuntimeError("Proposal batch unexpectedly truncated")
    pool = [r for r in session.records if r["status"] == "pending"]
    ids = shortlist(pool, frozen["shortlist_cap"])
    session.decision("shortlist", eligible=len(pool), selected=ids, rule=frozen["rule"])
    advance("shortlist")
    for cid in ids:
        session.tool("evaluate_candidate", {"candidate_id": cid})
    return ids
