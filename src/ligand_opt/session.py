"""Authoritative molecule state and evaluation budget, shared by all policies."""

from __future__ import annotations

import csv
import json
import shutil
import threading
import time
from collections import Counter
from pathlib import Path

from .activity import trace_call, trace_decision
from .assessments import candidate_assay, contact_evidence, pose_agreement
from .chemistry import FRAGMENTS, apply_edit, assess, atom_table, canonical
from .evidence import ASSAY_TOOL, Evidence
from .failure_credit import load_memory
from .funnel import plan as funnel_plan
from .harness_feedback import compact, context, inspection, remaining, review
from .models import Edit, Task
from .target_references import REFERENCE_TOOLS, alphafold_page
from .utils import redact, sha256, source_sha256, utc_now, versions, write_json


def observation(record: dict) -> dict:
    return {
        key: record[key]
        for key in (
            "candidate_id", "parent_smiles", "smiles", "edit", "status", "score",
            "feasible", "violations", "properties", "similarity", "error", "contacts",
            "duplicate_of",
        )
        if key in record
    }


class MolecularSession:
    def __init__(self, task: Task, output: Path, method: str, seed: int, dock, pocket_context,
                 *, review_plan: dict | None = None, pool_policy: dict | None = None):
        self.task, self.method, self.seed = task, method, seed
        self.evidence = Evidence(task)
        self.references = self.evidence.references
        self.output = output.resolve()
        if self.output.exists() and any(self.output.iterdir()):
            raise ValueError(f"Output directory must be empty: {self.output}")
        self.output.mkdir(parents=True, exist_ok=True)
        snapshot = self.output / "source_snapshot"
        snapshot.mkdir()
        for path in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(path, snapshot / path.name)
        self.started = time.monotonic()
        self.initial_smiles = canonical(task.initial_ligand.smiles)
        self.dock, self.pocket_context = dock, pocket_context
        self.records: list[dict] = []
        self.seen: dict[str, str] = {}
        self.calls = self.proposals = self.steps = self.tool_calls = 0
        self.tool_counts = Counter()
        self.assessments = self.cached_evaluations = 0
        self.inspected: set[str] = set()
        self.checks: dict[str, dict[str, int]] = {}
        self.initial = self.best = self.submitted = None
        self.funnel = None
        self.selection_plan = (funnel_plan(seed, task.budget.max_docking_evaluations, method)
                               if method in {"funnel", "iterative"} else None)
        self.pool_policy = None
        if pool_policy is not None:
            from .edit_policy import validate_policy

            if method != "iterative":
                raise ValueError("A ranked proposal pool requires iterative design")
            self.pool_policy = validate_policy(pool_policy)
            self.selection_plan["edit_policy_sha256"] = self.pool_policy["sha256"]
            write_json(self.output / "edit_policy.json", self.pool_policy)
        self.pocket: dict = {}
        self.experiment = None
        self.closed = False
        self.lock = threading.RLock()
        self.api_usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        self.tool_errors: list[dict] = []
        self.failure_memory = load_memory(task.codex.failure_memory)
        if task.codex.failure_memory is not None:
            write_json(self.output / "failure_memory_snapshot.json", self.failure_memory)
        reference_hash = None
        if self.references:
            frozen = self.output / "target_references.json"
            write_json(frozen, self.references)
            reference_hash = sha256(frozen)
        assay_hash = None
        if self.evidence.assays:
            frozen = self.output / "assay_evidence.json"
            write_json(frozen, self.evidence.assays)
            assay_hash = sha256(frozen)
        write_json(self.output / "protocol.json", {
            "target_references_sha256": reference_hash,
            "assay_evidence_sha256": assay_hash,
            "evidence": self.evidence.context(),
            "started_at": utc_now(), "task": task.model_dump(mode="json"),
            "method": method, "seed": seed, "versions": versions(),
            "source_sha256": source_sha256(),
            "receptor_sha256": sha256(task.target.receptor_pdbqt),
            "reference_sha256": sha256(task.initial_ligand.reference_sdf)
            if task.initial_ligand.reference_sdf else None,
            "protocol_version": "ligopt-v3",
            **({"review_plan": review_plan} if review_plan is not None else {}),
            **({"selection_plan": self.selection_plan} if self.selection_plan else {}),
            "failure_credit_enabled": task.codex.failure_credit,
            "failure_memory_sha256": self.failure_memory.get("sha256"),
            "interpretation": "Computational optimization; no experimental validation",
            "step_semantics": "edit batches" if method in {"codex", "interactive", "claude", "funnel", "iterative", "rsi"} else "policy rounds",
        })

    def event(self, record: dict):
        with (self.output / "trajectory.jsonl").open("a") as stream:
            stream.write(redact(json.dumps(record, ensure_ascii=False, allow_nan=False)) + "\n")

    def decision(self, stage: str, **evidence):
        """Keep policy decisions separate from the candidate event stream."""
        entry = {"stage": stage, "step": self.steps, "docking_used": self.calls,
                 "proposals_used": self.proposals, **evidence}
        with (self.output / "decisions.jsonl").open("a") as stream:
            stream.write(redact(json.dumps(entry, ensure_ascii=False, allow_nan=False)) + "\n")

        trace_decision(stage, entry)

    def new_record(self, **fields) -> dict:
        record = {"candidate_id": f"c{len(self.records):04d}", "step": self.steps, **fields}
        self.records.append(record)
        return record

    def initialize(self, *, experiment=None):
        self.initial = self.new_record(
            smiles=self.initial_smiles, parent_smiles=None, edit=None, is_initial=True,
            status="pending",
        )
        self.seen[self.initial_smiles] = self.initial["candidate_id"]
        if experiment is not None:
            # An experiment can expose multiple evaluators. None runs implicitly.
            self.experiment = experiment
            self.initial["status"] = "reference"
            return
        self.evaluate(self.initial["candidate_id"])
        if self.initial["status"] != "ok":
            raise RuntimeError("Initial ligand docking failed; inspect candidates/c0000")
        self.best = self.initial
        self.pocket = self.pocket_context(self.task)

    def candidate(self, candidate_id: str) -> dict:
        if candidate_id == "initial" and self.initial is not None:
            return self.initial
        if candidate_id == "best" and self.best is not None:
            return self.best
        for record in self.records:
            if record["candidate_id"] == candidate_id:
                return record
        raise ValueError("Unknown candidate_id")

    def require_open(self):
        if self.closed:
            raise ValueError("Task is closed; no further state changes are allowed")

    def budget_reason(self) -> str | None:
        if self.calls >= self.task.budget.max_docking_evaluations:
            return "docking_budget"
        if self.proposals >= self.task.budget.max_proposals:
            return "proposal_budget"
        return None

    def propose(self, parent_id: str, edit: Edit, *, citations=(), evidence_note="") -> dict:
        with self.lock:
            self.require_open()
            reason = self.budget_reason()
            if reason:
                raise ValueError(reason)
            parent = self.candidate(parent_id)
            if parent.get("status") != "ok" and not (
                self.experiment is not None and parent is self.initial
            ):
                raise ValueError("Parent must be an evaluated candidate")
            self.proposals += 1
            record = self.new_record(
                parent_smiles=parent["smiles"], parent_id=parent["candidate_id"],
                edit=edit.model_dump(), is_initial=False,
                evidence_ids=[entry["evidence_id"] for entry in citations],
                evidence_note=evidence_note,
            )
            try:
                smiles = apply_edit(parent["smiles"], edit)
                record["smiles"] = smiles
                if smiles in self.seen:
                    record.update(status="duplicate", duplicate_of=self.seen[smiles])
                else:
                    self.seen[smiles] = record["candidate_id"]
                    self.assessments += 1
                    record.update(assess(smiles, self.initial_smiles, self.task.constraints))
                    record["status"] = "pending" if record["feasible"] else "constraint_failed"
            except (ValueError, RuntimeError) as exc:
                record.update(status="invalid_edit", error=redact(str(exc)))
            self.event(record)
            self.decision("proposal", parent_id=parent["candidate_id"],
                          candidate_id=record["candidate_id"], edit=record["edit"],
                          evidence=list(citations), evidence_note=evidence_note,
                          status=record["status"], violations=record.get("violations", []))
            return record

    def evaluate(self, candidate_id: str) -> dict:
        with self.lock:
            self.require_open()
            record = self.candidate(candidate_id)
            # Repeated evaluations return cached results and cannot spend extra budget.
            if record.get("status") != "pending":
                self.cached_evaluations += 1
                return record
            if self.calls >= self.task.budget.max_docking_evaluations:
                raise ValueError("docking_budget")
            try:
                self.assessments += 1
                record.update(assess(record["smiles"], self.initial_smiles, self.task.constraints))
            except ValueError as exc:
                record.update(status="invalid", feasible=False, error=redact(str(exc)))
                self.event(record)
                return record
            if not record["feasible"] and not record.get("is_initial"):
                record["status"] = "constraint_failed"
                self.event(record)
                return record
            self.calls += 1  # An exception or timeout still consumes the evaluation.
            try:
                result = self.dock(
                    record["smiles"], self.task,
                    self.output / "candidates" / candidate_id, self.seed,
                )
                record.update(result)
            except Exception as exc:
                record.update(status="failed", error=redact(str(exc)))
            self.event(record)
            previous = self.best
            if record["status"] == "ok" and record["feasible"] and (
                self.best is None or not self.best.get("feasible")
                or record["score"] < self.best["score"]
            ):
                self.best = record
            self.decision("score_feedback", candidate_id=candidate_id, status=record["status"],
                          candidate_score=record.get("score"), feasible=record["feasible"],
                          previous_best_id=previous["candidate_id"] if previous else None,
                          previous_best_score=previous["score"] if previous else None,
                          best_after=self.best["candidate_id"] if self.best else None,
                          rule="Keep the lowest-scoring evaluated feasible candidate")
            return record

    def state(self) -> dict:
        describe = compact if self.task.codex.failure_credit else observation
        return {
            "task_id": self.task.task_id, "target": self.pocket,
            "constraints": self.task.constraints.model_dump(),
            "min_improvement": self.task.min_improvement,
            "budget": self.task.budget.model_dump(),
            "used": {"edit_batches": self.steps, "proposals": self.proposals,
                     "docking_evaluations": self.calls, "tool_calls": self.tool_calls},
            "initial": describe(self.initial) if self.initial else None,
            "best": describe(self.best) if self.best else None,
            "submitted_candidate_id": self.submitted["candidate_id"] if self.submitted else None,
            "closed": self.closed,
            "target_reference_sources": {k: v["status"] for k, v in
                                         self.references.get("sources", {}).items()},
            "evidence": self.evidence.context(),
            "candidate_checks": {cid: dict(checks) for cid, checks in self.checks.items()},
            **({"remaining": remaining(self), "failure_credit": context(self)}
               if self.task.codex.failure_credit else {}),
        }

    def tool(self, name: str, arguments: dict) -> dict:
        """Serialize all calls, including concurrent MCP requests, around the same ledger."""
        with self.lock:
            # A late transport retry must not append to the finalized autonomous trace.
            if self.method in {"codex", "rsi"} or self.experiment is not None:
                self.require_open()
            if self.tool_calls >= self.task.codex.max_tool_calls:
                raise ValueError("tool_call_budget")
            self.tool_calls += 1
            self.tool_counts[name] += 1
            action = trace_call("tool.started", name, arguments)
            try:
                result = self._tool(name, arguments)
                if self.method in {"codex", "rsi"} and name in {"edit_ligand", "evaluate_candidate"}:
                    # An earlier check cannot certify a new comparison, even if the leader stays.
                    self.checks.clear()
                if name == "inspect_ligand":
                    self.inspected.add(result["candidate_id"])
                if (name in REFERENCE_TOOLS or name == ASSAY_TOOL) and result.get("status", "ok") == "ok":
                    read = self.evidence.record(self.tool_calls, name, result)
                    self.decision("retrieve_evidence", **read, query=arguments)
                if name in {"inspect_contact_evidence", "inspect_pose_agreement"} or (
                    name == "check_candidate_assay" and result["status"] == "ok"
                ):
                    self.checks.setdefault(result["candidate_id"], {})[name] = self.tool_calls
            except Exception as exc:
                self.tool_errors.append({"tool_call_index": self.tool_calls, "tool": name,
                                         "arguments": arguments, "error": redact(str(exc))})
                self.log_tool(name, arguments, {"error": redact(str(exc))})
                trace_call("tool.failed", name, {"status": type(exc).__name__}, action)
                raise
            self.log_tool(name, arguments, result)
            trace_call("tool.failed" if "error" in result else "tool.completed", name, result, action)
            return result

    def log_tool(self, name: str, arguments: dict, result: dict):
        with (self.output / "tool_calls.jsonl").open("a") as stream:
            stream.write(redact(json.dumps({
                "index": self.tool_calls, "tool": name, "arguments": arguments,
                "result": result,
            }, ensure_ascii=False, allow_nan=False)) + "\n")

    def _tool(self, name: str, arguments: dict) -> dict:
        if self.experiment is not None:
            return self.experiment.call(self, name, arguments)
        return self._molecular_tool(name, arguments)

    def _molecular_tool(self, name: str, arguments: dict) -> dict:
        if name == ASSAY_TOOL:
            parent = self.candidate(arguments.get("candidate_id", "best"))
            if parent.get("status") != "ok":
                raise ValueError("Assay search requires an evaluated parent")
            return self.evidence.search(parent, arguments.get("limit", 5),
                                        arguments.get("min_similarity", 0.4))
        if name in REFERENCE_TOOLS:
            record = self.references.get("sources", {}).get(REFERENCE_TOOLS[name])
            if not record or record["status"] != "ok":
                raise ValueError("This source is unavailable in the frozen target references")
            data = record["data"]
            if name == "read_alphafold_db":
                data = alphafold_page(data, arguments.get("start_residue", 1), arguments.get("limit", 50))
            return {"retrieved_at": self.references["retrieved_at"], **record, "data": data}
        if name in {"check_candidate_assay", "inspect_contact_evidence", "inspect_pose_agreement"}:
            candidate = self.candidate(arguments.get("candidate_id", "best"))
            if name == "check_candidate_assay":
                return candidate_assay(self.task, self.initial, candidate)
            if name == "inspect_contact_evidence":
                return contact_evidence(self.task, self.initial, candidate)
            return pose_agreement(candidate)
        if name == "review_failures":
            if not self.task.codex.failure_credit:
                raise ValueError("Failure credit is disabled")
            return review(self)
        if name == "get_task_state":
            return self.state()
        if name == "get_history":
            offset = arguments.get("offset", 0)
            limit = arguments.get("limit", 10)
            if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 50:
                raise ValueError("Use a nonnegative integer offset and limit 1–50")
            return {"candidates": [observation(r) for r in self.records[offset:offset + limit]],
                    "total": len(self.records)}
        if name == "inspect_ligand":
            candidate = self.candidate(arguments["candidate_id"])
            if "smiles" not in candidate:
                raise ValueError("Candidate has no valid molecule")
            return {**observation(candidate), "atom_table": atom_table(candidate["smiles"]),
                    "attachment_examples": FRAGMENTS,
                    **(inspection(self, candidate) if self.task.codex.failure_credit else {})}
        self.require_open()
        if name == "edit_ligand":
            if self.steps >= self.task.budget.max_steps:
                raise ValueError("step_budget")
            reason = self.budget_reason()
            if reason:
                raise ValueError(reason)
            edits = arguments["edits"]
            if not 1 <= len(edits) <= self.task.budget.candidates_per_step:
                raise ValueError("Edit batch exceeds candidates_per_step or is empty")
            # A malformed tail must not consume a step or leave a partially executed batch.
            validated = [Edit.model_validate(item) for item in edits]
            def queue_full():
                # The staged policy explicitly prunes this bounded pool before evaluation.
                if self.selection_plan:
                    return False
                return self.task.codex.failure_credit and sum(
                    r.get("status") == "pending" for r in self.records
                ) >= self.task.budget.max_docking_evaluations - self.calls

            if queue_full():
                raise ValueError("Evaluate existing pending candidates before creating more")
            parent = self.candidate(arguments["parent_id"])
            if parent.get("status") != "ok":
                raise ValueError("Parent must be an evaluated candidate")
            note = arguments.get("evidence_note", "")
            citations = self.evidence.citations(parent["candidate_id"],
                                                arguments.get("evidence_ids", []), note)
            self.steps += 1
            results = []
            for edit in validated:
                if self.budget_reason() or queue_full():
                    break
                results.append(observation(self.propose(parent["candidate_id"], edit,
                                                        citations=citations, evidence_note=note)))
            return {"candidates": results, "state": self.state(),
                    "unattempted_edits": len(edits) - len(results)}
        if name == "evaluate_candidate":
            record = self.evaluate(arguments["candidate_id"])
            result = observation(record)
            if record["status"] == "ok" and record.get("parent_id"):
                parent = self.candidate(record["parent_id"])
                result["parent_id"] = parent["candidate_id"]
                result["gain_vs_parent_kcal_mol"] = round(parent["score"]-record["score"], 6)
            if self.task.codex.failure_credit:
                result.update(remaining=remaining(self), failure_credit=context(self),
                              best=compact(self.best))
            return result
        if name == "submit_candidate":
            candidate = self.candidate(arguments["candidate_id"])
            if candidate.get("status") != "ok" or not candidate.get("feasible"):
                raise ValueError("Submission requires a successfully evaluated, feasible candidate")
            if self.method in {"codex", "rsi"} and any(r["status"] == "pending" for r in self.records):
                raise ValueError("Evaluate all pending candidates before submission")
            if self.selection_plan:
                if not self.funnel or candidate["candidate_id"] != self.funnel["chosen"]:
                    raise ValueError("Submit the locked result of the finalist comparison")
            elif self.task.codex.failure_credit and self.best and self.best.get("feasible") and (
                candidate["score"] > self.best["score"]
            ):
                raise ValueError(
                    f"Better evaluated candidate exists: {self.best['candidate_id']} "
                    f"score={self.best['score']}; explicitly submit that candidate."
                )
            if self.evidence.mode == "required" and self.method in {"interactive", "codex", "rsi"}:
                if not self.evidence.reads:
                    raise ValueError("Read available evidence before submitting in required mode")
                checks = self.checks.get(candidate["candidate_id"], {})
                if "check_candidate_assay" not in checks:
                    raise ValueError("Call check_candidate_assay on the selected ID before submission")
            self.submitted = candidate
            self.closed = True
            return {"submitted": observation(candidate)}
        raise ValueError("Unknown tool")

    def finish(self, status: str, stopping_reason: str, error: Exception | None = None) -> dict:
        with self.lock:
            self.closed = True
        eligible = [r for r in self.records if r.get("status") == "ok" and r.get("feasible")]
        best = min(eligible, key=lambda r: r["score"]) if eligible else None
        # Codex is evaluated on its submitted molecule, not a silently substituted best one.
        explicit = self.method in {"codex", "bindclaw", "claude", "interactive", "guided", "funnel", "iterative", "rsi"}
        selected = self.submitted if explicit else best
        initial_score = self.initial.get("score") if self.initial else None
        best_score = selected.get("score") if selected else None
        assay = candidate_assay(self.task, self.initial, selected) if selected else {}
        self.decision("final_selection", candidate_id=selected["candidate_id"] if selected else None,
                      selection="explicit_submission" if explicit else "best_feasible_score",
                      stopping_reason=stopping_reason, assay=assay,
                      checks=self.checks.get(selected["candidate_id"], {}) if selected else {},
                      evidence_ids=selected.get("evidence_ids", []) if selected else [],
                      properties=selected.get("properties") if selected else None,
                      similarity=selected.get("similarity") if selected else None)
        improvement = assay.get("improvement_kcal_mol")
        fatal = {"type": type(error).__name__, "message": redact(str(error))} if error else None
        cited = {i for record in self.records for i in record.get("evidence_ids", [])}
        reads = self.evidence.reads
        if fatal:
            write_json(self.output / "error.json", fatal)
        summary = {
            "task_id": self.task.task_id, "target": self.task.target.name,
            "method": self.method, "seed": self.seed, "status": status,
            "stopping_reason": stopping_reason, "initial_score": initial_score,
            "best_score": best_score, "improvement_kcal_mol": improvement,
            "computational_success": bool(status == "completed" and assay.get("passes_computational_assay")),
            "experimentally_validated": False,
            "best_smiles": selected["smiles"] if selected else None,
            "selected_candidate_id": selected["candidate_id"] if selected else None,
            "best_observed_candidate_id": best["candidate_id"] if best else None,
            "best_observed_score": best["score"] if best else None,
            "proposals": self.proposals, "docking_evaluations": self.calls,
            **({"selection_dockings": self.funnel["selection_dockings"],
                "funnel_sha256": sha256(self.output / "funnel.json")} if self.funnel else {}),
            "successful_dockings": sum(r.get("status") == "ok" for r in self.records),
            "feasible_docked_candidates": len(eligible), "steps": self.steps,
            "tool_calls": self.tool_calls, "api_usage": self.api_usage,
            "tool_caller": {"codex": "openai_mcp", "interactive": "stdin", "rsi": "local_mcp"}.get(
                self.method, "local_policy"),
            "tool_calls_by_name": dict(self.tool_counts), "tool_errors": len(self.tool_errors),
            "operations": {"proposals": self.proposals, "constraint_checks": self.assessments,
                           "docking_evaluations": self.calls, "cached_evaluations": self.cached_evaluations},
            "evidence": {"mode": self.evidence.mode, "available_tools": self.evidence.tools
                         + ([ASSAY_TOOL] if self.evidence.assays else []),
                         "successful_reads": len(reads),
                         "reads_by_tool": dict(Counter(e["tool"] for e in reads.values())),
                         "assay_hits_returned": sum(len(e.get("source_rows", [])) for e in reads.values()),
                         "cited_read_ids": sorted(cited), "uncited_read_ids": sorted(reads.keys() - cited),
                         "proposals_with_citations": sum(bool(r.get("evidence_ids")) for r in self.records),
                         "selected_proposal_read_ids": selected.get("evidence_ids", []) if selected else []},
            "wall_seconds": time.monotonic() - self.started,
            "output_directory": str(self.output), "error": fatal,
        }
        report = review(self, summary)
        summary["failure_credit"] = {"event_count": report["event_count"],
                                     "counts": report["counts"]}
        write_json(self.output / "summary.json", summary)
        with (self.output / "candidates.csv").open("w") as stream:
            fields = ["candidate_id", "step", "status", "smiles", "parent_smiles", "edit",
                      "score", "feasible", "is_initial", "violations", "error", "wall_seconds"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for record in self.records:
                writer.writerow({k: redact(str(v)) if isinstance(v, (dict, list, str)) else v
                                 for k, v in record.items() if k in fields})
        if selected:
            shutil.copyfile(selected["pose_sdf"], self.output / "best_ligand.sdf")
        return summary
