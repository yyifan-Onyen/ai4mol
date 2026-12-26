from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from .chemistry import enumerate_edits
from .docking import dock, pocket_context
from .models import Task
from .session import MolecularSession, observation
from .utils import redact, write_json

METHODS = ("fixed", "greedy", "openai", "codex", "geometry", "interactive", "rsi")


def run_task(
    task: Task, output: Path, method: str = "greedy", seed: int = 2026, model: str | None = None,
    *, review: bool = False, edit_policy: Path | None = None,
) -> dict:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if edit_policy is not None and method not in {"codex", "rsi"}:
        raise ValueError("Edit policy requires --method rsi or codex")
    policy = None
    if edit_policy is not None:
        from .edit_policy import load_policy

        policy = load_policy(edit_policy)
    if method == "rsi":
        from .rsi_search import run_local

        return run_local(task, output, seed=seed, policy=policy, review=review)
    session = MolecularSession(task, output, method, seed, dock, pocket_context)
    if policy is not None:
        session.edit_policy = policy
        write_json(session.output / "edit_policy.json", policy)
        session.decision("freeze_policy", sha256=policy["sha256"], mode="advice_only")
    if review:
        review_seed = seed + 1
        review_effort = min(128, task.docking.exhaustiveness * 2)
        session.decision("freeze_review", review_seed=review_seed,
                         review_exhaustiveness=review_effort, review_max_dockings=2)
    status, stopping_reason, error = "completed", "step_budget", None
    try:
        session.initialize()
        if method == "codex":
            from .codex_harness import run_codex

            run_codex(session, model)
            if session.submitted is None:
                raise RuntimeError("Codex ended without submitting an evaluated candidate")
            stopping_reason = "submitted"
        elif method == "interactive":
            stopping_reason = run_interactive(session)
        else:
            stopping_reason = run_policy(session, method, model)
    except Exception as exc:
        status, stopping_reason, error = "failed", "execution_error", exc
    summary = session.finish(status, stopping_reason, error)
    if review and status == "completed" and summary["selected_candidate_id"]:
        from .workflow_replay import verify_submission

        report = verify_submission(output, review_seed, review_effort)
        # The committed search summary must remain unchanged after review.
        return {**summary, "review": {"path": str(output / "review" / "review.json"),
                                      "docking_calls": report["docking_calls"], "assay": report["assay"]}}
    return summary


def run_interactive(session: MolecularSession) -> str:
    """Drive the existing domain tool protocol over JSON lines or replay a saved tool log."""
    for line in sys.stdin:
        call = json.loads(line)
        try:
            result = session.tool(call["tool"], call["arguments"])
        except ValueError as exc:
            result = {"error": redact(str(exc))}
        print(redact(json.dumps(result, ensure_ascii=False)), flush=True)
        if session.submitted is not None:
            return "submitted"
    raise ValueError("Input ended before an evaluated candidate was explicitly submitted")


def run_policy(session: MolecularSession, method: str, model: str | None) -> str:
    if method == "geometry":
        from .workflow_replay import feedback_search

        return feedback_search(session)
    task = session.task
    planners: dict = {}
    randomizer = random.Random(session.seed)
    if method == "openai":
        from .planner import OpenAIPlanner

        planners["openai"] = OpenAIPlanner(model)
    for step in range(1, task.budget.max_steps + 1):
        if reason := session.budget_reason():
            return reason
        session.steps = step
        parent = session.initial if method == "fixed" else session.best
        if method == "openai":
            session.api_usage["requests"] += 1
            batch, usage = planners["openai"].propose(
                task, observation(parent), [observation(r) for r in session.records], session.pocket
            )
            session.api_usage["input_tokens"] += usage["input_tokens"]
            session.api_usage["output_tokens"] += usage["output_tokens"]
            write_json(session.output / f"api_step_{step:03d}.json", usage)
            if batch.stop:
                return "planner_stop"
            edits = batch.proposals[: task.budget.candidates_per_step]
            if not edits:
                return "empty_proposals"
        else:
            if parent["smiles"] not in planners:
                planners[parent["smiles"]] = iter(
                    enumerate_edits(parent["smiles"], randomizer.randrange(1, 2147483646))
                )
            edits = planners[parent["smiles"]]
        evaluated = considered = 0
        for edit in edits:
            if reason := session.budget_reason():
                return reason
            considered += 1
            candidate = session.propose(parent["candidate_id"], edit)
            if candidate.get("status") == "pending":
                session.evaluate(candidate["candidate_id"])
            if candidate.get("status") == "ok":
                evaluated += 1
            if method != "openai" and evaluated >= task.budget.candidates_per_step:
                break
        if not considered:
            return "edits_exhausted"
    return session.budget_reason() or "step_budget"


def benchmark(
    tasks: list[Task], methods: list[str], seeds: list[int], output: Path, model: str | None = None
) -> dict:
    if len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("Benchmark task_id values must be unique")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Benchmark output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for task in tasks:
        for method in methods:
            for seed in seeds:
                result = run_task(
                    task, output / task.task_id / method / f"seed_{seed}", method, seed, model
                )
                results.append(result)
                write_json(output / "runs.json", results)
    aggregates = []
    for method in methods:
        subset = [r for r in results if r["method"] == method]
        targets = sorted({r["target"] for r in subset})
        target_rates = {
            target: sum(r["computational_success"] for r in subset if r["target"] == target)
            / sum(r["target"] == target for r in subset)
            for target in targets
        }
        aggregates.append(
            {
                "method": method,
                "runs": len(subset),
                "failed_runs": sum(r["status"] != "completed" for r in subset),
                "success_rate": sum(r["computational_success"] for r in subset) / len(subset),
                "macro_target_success_rate": sum(target_rates.values()) / len(target_rates),
                "success_by_target": target_rates,
                "total_docking_evaluations": sum(r["docking_evaluations"] for r in subset),
                "total_tool_calls": sum(r.get("tool_calls", 0) for r in subset),
                "total_proposals": sum(r.get("proposals", 0) for r in subset),
                "runs_with_evidence_available": sum(
                    bool(r.get("evidence", {}).get("available_tools")) for r in subset),
                "runs_with_evidence_reads": sum(
                    bool(r.get("evidence", {}).get("successful_reads")) for r in subset),
                "runs_with_cited_proposals": sum(
                    bool(r.get("evidence", {}).get("proposals_with_citations")) for r in subset),
                "total_wall_seconds": sum(r["wall_seconds"] for r in subset),
            }
        )
    report = {"aggregates": aggregates, "runs": results, "experimentally_validated": False}
    write_json(output / "benchmark.json", report)
    return report
