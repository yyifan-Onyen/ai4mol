"""CPU-only decision policies for the public small-molecule development task."""
from __future__ import annotations

from pathlib import Path

from .assessments import candidate_assay
from .chemistry import assess, molecule
from .docking import dock, pocket_context
from .models import Budget, Edit, Task
from .reassessment import finished_run
from .session import MolecularSession
from .utils import sha256, write_json


def carbon_sites(parent):
    """Canonical carbon indices with a replaceable H in the observed Vina pose."""
    mol = molecule(parent["smiles"])
    return [row for row in parent["contacts"]["ligand_atom_geometry"]
            if row["element"] == "C"
            and mol.GetAtomWithIdx(row["ligand_atom_index"]).GetTotalNumHs() > 0]


def feedback_search(session):
    """Rank sites by measured clearance, then decide whether to keep each parent."""
    attempted = set()
    task = session.task
    for step in range(1, task.budget.max_steps + 1):
        if reason := session.budget_reason():
            return reason
        session.steps = step
        parent = session.best
        sites = sorted(carbon_sites(parent),
                       key=lambda row: (abs(row["nearest_distance_angstrom"] - 4.5),
                                        row["ligand_atom_index"]))
        # A local heuristic: probe a site close to the receptor but with some clearance.
        choices = ((site, group) for site in sites for group in ("[*]F", "[*]O")
                   if (parent["candidate_id"], site["ligand_atom_index"], group) not in attempted)
        for _ in range(task.budget.candidates_per_step):
            if reason := session.budget_reason():
                return reason
            choice = next(choices, None)
            if choice is None:
                return "edits_exhausted"
            site, fragment = choice
            index = site["ligand_atom_index"]
            attempted.add((parent["candidate_id"], index, fragment))
            distance = site["nearest_distance_angstrom"]
            edit = Edit(operation="attach", atom_index=index, fragment_smiles=fragment,
                        rationale=f"Probe clearance at carbon {index}: {distance:.3f} Å from "
                                  f"{site['nearest_residue']}; target distance 4.5 Å. "
                                  "Try the next unused small substituent at this site.")
            session.decision("choose_edit", parent_id=parent["candidate_id"],
                             parent_score=parent["score"], geometry=site,
                             site_target_angstrom=4.5, fragment=fragment)
            candidate = session.propose(parent["candidate_id"], edit)
            if candidate["status"] == "pending":
                session.evaluate(candidate["candidate_id"])
        session.decision("next_parent", candidate_id=session.best["candidate_id"],
                         score=session.best["score"], prior_parent=parent["candidate_id"],
                         remaining_dockings=task.budget.max_docking_evaluations - session.calls,
                         rule="Use the best feasible score; try an unused edit if the parent is retained")
    return session.budget_reason() or "step_budget"


def staged_search(session):
    task = session.task
    parent = session.initial
    sites = sorted(carbon_sites(parent), key=lambda row: row["ligand_atom_index"])
    # Generate before docking; enumerate each site once per sweep through the vocabulary.
    fragments = ("[*]F", "[*]O", "[*]Cl")
    choices = iter((site["ligand_atom_index"], fragments[(pos + sweep) % len(fragments)])
                   for sweep in range(len(fragments)) for pos, site in enumerate(sites))
    pool = []
    for step in range(1, task.budget.max_steps + 1):
        if session.budget_reason():
            break
        session.steps = step
        for _ in range(task.budget.candidates_per_step):
            if session.budget_reason():
                break
            item = next(choices, None)
            if item is None:
                break
            index, fragment = item
            edit = Edit(operation="attach", atom_index=index, fragment_smiles=fragment,
                        rationale="Sample different carbon sites and small substituents before ranking.")
            candidate = session.propose(parent["candidate_id"], edit)
            if candidate["status"] == "pending":
                pool.append(candidate)
        if item is None:
            break
    ranked = sorted(pool, key=lambda row: (-row["similarity"], row["candidate_id"]))
    used_sites = set()
    shortlist = []
    for row in ranked:
        index = row["edit"]["atom_index"]
        if index not in used_sites and len(shortlist) < task.budget.max_docking_evaluations - session.calls:
            shortlist.append(row)
            used_sites.add(index)
    session.decision("shortlist", ranked=[{"id": r["candidate_id"], "similarity": r["similarity"],
                                           "atom_index": r["edit"]["atom_index"]} for r in ranked],
                     selected=[r["candidate_id"] for r in shortlist],
                     rule="Hard constraints, then highest similarity; one candidate per edited site")
    for row in shortlist:
        session.evaluate(row["candidate_id"])
    return "shortlist_evaluated"


def verify_submission(run: Path, seed: int, exhaustiveness: int, *, output: Path | None = None,
                      dock_fn=None):
    """Read only committed search artifacts. Redock both roles on an independent search seed."""
    task, protocol, candidates = finished_run(run)
    reference = task.initial_ligand.reference_sdf
    if protocol.get("review_plan") and (
        sha256(reference) if reference else None
    ) != protocol["reference_sha256"]:
        raise ValueError("Reference pose has changed since the original run")
    task.docking.exhaustiveness = exhaustiveness
    output = output or run / "review"
    output.mkdir(exist_ok=False)
    results = {}
    for cid, smiles in candidates.items():
        check = assess(smiles, task.initial_ligand.smiles, task.constraints)
        result = (dock_fn or dock)(smiles, task, output / cid, seed)
        results[cid] = {"candidate_id": cid, "smiles": smiles, **check, **result,
                        "is_initial": cid == "c0000"}
    selected = next(reversed(candidates))
    assay = candidate_assay(task, results["c0000"], results[selected])
    complete = all(r["status"] == "ok" for r in results.values())
    report = {"summary_sha256": sha256(run / "summary.json"), "seed": seed,
              "exhaustiveness": exhaustiveness, "selected_candidate_id": selected,
              "baseline_candidate_id": "c0000", "docking_calls": len(results),
              "status": "completed" if complete else "failed", "results": results, "assay": assay}
    write_json(output / "review.json", report)
    if not complete:
        raise RuntimeError(f"Post-submission docking failed; see {output / 'review.json'}")
    return report


def replay(task: Task, output: Path, method: str, seed: int, search_dockings: int | None):
    if search_dockings is not None:
        task = task.model_copy(deep=True)
        task.budget = Budget(**{**task.budget.model_dump(), "max_docking_evaluations": search_dockings})
    session = MolecularSession(task, output, method, seed, dock, pocket_context)
    review_seed = seed + 1
    review_effort = min(128, task.docking.exhaustiveness * 2)
    session.decision("freeze", actor="local deterministic policy", method=method,
                     budget=task.budget.model_dump(), constraints=task.constraints.model_dump(),
                     scoring=task.docking.model_dump(), min_improvement=task.min_improvement,
                     review_seed=review_seed if method == "claude" else None,
                     review_exhaustiveness=review_effort if method == "claude" else None,
                     review_max_dockings=2 if method == "claude" else 0)
    try:
        session.initialize()
        reason = feedback_search(session) if method == "bindclaw" else staged_search(session)
        session.tool("submit_candidate", {"candidate_id": session.best["candidate_id"]})
    except Exception as exc:
        return session.finish("failed", "execution_error", exc)
    summary = session.finish("completed", reason)
    if method == "claude":
        verify_submission(session.output, review_seed, review_effort)
    return summary
