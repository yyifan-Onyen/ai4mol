"""Separate grounded observations from the model's proposed next experiment."""

from __future__ import annotations

import json
import re

from . import openai_api
from .memory_bank import fingerprint, measurement_key

PROMPT = """Review this experiment as the experiment planner. Pick the most important
documented finding and a useful tool for the NEXT experiment. Return the finding ID, tool and a
target from the supplied list. Use any_new for a different design, control for a comparator,
or an existing design label to reassess that exact molecule. Write one short, testable change
with a measurable expected outcome consistent with that choice. Distinguish case evidence (tested but
unsupported), agent choice (a useful test was available but skipped), workflow failure (missing
capability, rejected action, budget or tool failure) and unresolved uncertainty. You may propose
a different design, condition or comparison. Do not claim the cause is proven or invent results.
Only cite supplied observations. Give a concise predicted outcome for this test.
Do not name additional tools, designs, or invent condition IDs."""


def check_proposal(tool, target, description, methods, designs):
    """Do not teach the next model conflicting tool and target references in a free-text note."""

    def mentions(token):
        expression = r"(?<!\w)" + r"[-_ ]?".join(re.escape(c) for c in token) + r"(?!\w)"
        return re.search(expression, description, re.I)

    mismatches = [k for k in methods if k != tool and mentions(k)]
    # Match complete labels first. An edit ending in C is a prefix of C#N or C(=O)N.
    labels = sorted(designs, key=len, reverse=True)
    if labels:
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, labels)) + r")(?![\w#=])"
        mismatches.extend({name for name in re.findall(pattern, description) if name != target})
    return sorted(mismatches)


def diagnose(tools, turns):
    findings = []

    def add(category, reason, **evidence):
        findings.append(
            dict(id=f"e{len(findings) + 1}", category=category, reason=reason, **evidence)
        )

    for turn in turns:
        if turn.get("status") in {"failed", "rejected"}:
            add("workflow", "action_rejected", turn=turn["turn"], tool=turn.get("tool"))
    for failure in tools.failures:
        add(
            "workflow",
            "tool_unavailable",
            **{k: v for k, v in failure.items() if k != "reason"},
            detail=failure["reason"],
        )
    if tools.selection is None and not tools.boundary and not tools.continuing:
        add("workflow", "no_committed_decision")
    for assay in tools.measurement_history:
        if assay["status"] == "threshold_not_met":
            add(
                "case",
                "prior_assay_cutoff_missed",
                design=assay["design"],
                report=assay["report_sha256"],
                hits=assay["passed"],
                total=assay["pairs"],
            )
    evidence = tools.evidence()
    tested = {r["candidate_id"] for r in tools.prior if r["method"] in tools.goal_tests}
    for n, row in enumerate(tools.observations, 1):
        if not row["control"] and row["method"] in tools.goal_tests:
            tested.add(row["candidate_id"])
        if "hits" in row and row["hits"] < row["total"] and row["method"] != "evaluate_candidate":
            add(
                "case",
                "incomplete_support",
                observation=n,
                design=row["design"],
                method=row["method"],
                hits=row["hits"],
                total=row["total"],
                problems=row.get("problems", []),
            )
    offered = {k for t in turns for k in t["offered"]}
    if not tools.plugins:
        scores = [r for r in evidence if "binary_vina" in r]
        baseline = next((r for r in scores if r["control"]), None)
        if scores and baseline is None:
            add(
                "agent_choice" if "evaluate_candidate" in offered else "workflow",
                "missing_comparison",
                controls=["c0000"],
            )
        if baseline:
            for row in scores:
                if row["control"]:
                    continue
                delta = baseline["binary_vina"] - row["binary_vina"]
                if delta < tools.session.task.min_improvement:
                    add(
                        "case",
                        "docking_cutoff_missed",
                        design=row["design"],
                        improvement=round(delta, 5),
                        required=tools.session.task.min_improvement,
                    )
        if not any(not r["control"] for r in tools.observations):
            add("agent_choice" if "edit_ligand" in offered else "workflow", "no_new_measurement")
    for provider in tools.plugins:
        for finding in provider.diagnostics(tools, offered):
            add(**finding)
    if tools.research:
        past = {measurement_key(r) for r in tools.prior}
    else:
        past = {
            measurement_key(r) for trial in tools.memory["recent"] for r in trial["observations"]
        }
        past.update(measurement_key(r) for r in tools.memory.get("measurements", []))
    for r in tools.observations:
        if (
            r.get("cached")
            and not r["control"]
            and (r["design"], r["method"], r["condition"]) in past
        ):
            add(
                "uncertain",
                "cached_replay",
                design=r["design"],
                method=r["method"],
                condition=r["condition"],
            )
    # A tied observation warrants an explanation. Keep the actual submission unchanged.
    if tools.selection:
        lead = tools.selection[0]
        note = next((a["note"] for a in tools.choices if a["tool"] == "submit_candidate"), "")
        for r in evidence:
            if (
                r["candidate_id"] != lead
                or not r.get("hits")
                or r["method"] not in tools.goal_tests
            ):
                continue
            for other in evidence:
                if (
                    other["control"]
                    or other["candidate_id"] in tools.selection
                    or other["design"] in note
                    or other["candidate_id"] in note
                ):
                    continue
                if all(other.get(k) == r[k] for k in ("method", "condition", "hits", "total")):
                    add(
                        "agent_choice",
                        "unexplained_tie",
                        design=other["design"],
                        selected=r["design"],
                        method=r["method"],
                        condition=r["condition"],
                        hits=r["hits"],
                        total=r["total"],
                    )
    for cid in tools.selection or ():
        tests = [
            r
            for r in evidence
            if r["candidate_id"] == cid and r["method"] in tools.goal_tests and "hits" in r
        ]
        if tests and not any(r["hits"] for r in tests):
            add(
                "agent_choice",
                "selected_without_support",
                design=tools.candidates[cid]["name"],
                observations=len(tests),
            )
    for cid, row in tools.candidates.items():
        if cid == "c0000" or cid in tested:
            continue
        # An ID can only be used after its proposal. Verify the agent actually had a choice.
        available = sorted(
            {
                tool
                for t in turns
                if isinstance(t["offered"], dict)
                for tool, choices in t["offered"].items()
                if tool in tools.goal_tests and any(c.split(":")[0] == cid for c in choices)
            }
        )
        failed = any(
            f["choice"].split(":")[0] == cid and f["tool"] in tools.goal_tests
            for f in tools.failures
        )
        if not failed:
            add(
                "agent_choice" if available else "workflow",
                "untested_proposal",
                design=row["name"],
                available=available,
            )
    if not findings:
        add("uncertain", "no_observed_failure", tests=len(tools.observations))
    return findings


def findings_for(session, tools):
    log = session.output / "model_turns.jsonl"
    turns = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
    return diagnose(tools, turns)


def reflect(session, tools, model, policy, goal):
    findings = findings_for(session, tools)
    options = sorted(set(tools.descriptions) - {"submit_candidate", "continue_search"})
    facts = dict(
        goal=goal,
        findings=findings,
        observations=tools.observations,
        prior_in_run=tools.prior,
        comparisons=tools.comparisons,
        selected=tools.selection,
        coverage=tools.coverage(),
        targets=[
            "any_new",
            "control",
            *[v["name"] for k, v in tools.candidates.items() if k != "c0000"],
        ],
        available_next=options,
        tools=tools.descriptions,
    )
    if tools.research:
        facts["notebook"] = tools.notebook
    if tools.measurement_history:
        facts["measurement_history"] = tools.measurement_history
    if model:
        outputs = [
            dict(
                role="system",
                content=PROMPT
                + " Return JSON with string fields finding, tool, target and experiment.",
            ),
            dict(role="user", content=json.dumps(facts)),
        ]
        with openai_api.client() as client:
            reply = openai_api.complete(
                client,
                outputs,
                model=model,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "reflection",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "finding": {"type": "string", "enum": [r["id"] for r in findings]},
                                "tool": {"type": "string", "enum": options},
                                "target": {"type": "string", "enum": facts["targets"]},
                                "experiment": {"type": "string"},
                            },
                            "required": ["finding", "tool", "target", "experiment"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
        value = json.loads(reply.choices[0].message.content)
        usage = dict(
            input_tokens=reply.usage.prompt_tokens,
            output_tokens=reply.usage.completion_tokens,
            resolved_model=reply.model,
            cached_input_tokens=getattr(
                getattr(reply.usage, "prompt_tokens_details", None), "cached_tokens", 0
            )
            or 0,
        )
    else:
        value, usage = policy.reflect(PROMPT, facts)
    ref = next((r for r in findings if r["id"] == value["finding"]), None)
    if (
        ref is None
        or value["tool"] not in options
        or not value["experiment"].strip()
        or value["target"] not in facts["targets"]
    ):
        raise ValueError("Unverifiable reflection")
    note = value["experiment"][:420]
    conflicts = check_proposal(value["tool"], value["target"], note, options, facts["targets"][2:])
    rejected = note if conflicts else None
    revision = None
    if conflicts and not model and hasattr(policy, "revise"):
        revision = dict(original_conflicts=conflicts)
        note, stats = policy.revise(
            goal, ref, value["tool"], tools.descriptions[value["tool"]], value["target"]
        )
        note = note[:420]
        revision["usage"] = stats
        for key in ("input_tokens", "output_tokens"):
            usage[key] = usage.get(key, 0) + stats.get(key, 0)
        conflicts = check_proposal(
            value["tool"], value["target"], note, options, facts["targets"][2:]
        )
        if not note.strip() or note == "No note supplied":
            conflicts.append("empty_revision")
    return dict(
        findings=findings,
        focus=ref,
        next_tool=value["tool"],
        target=value["target"],
        proposed_change=note if not conflicts else None,
        conflicts=conflicts,
        rejected_note=rejected,
        revision=revision,
        facts_sha256=fingerprint(facts),
        usage=usage,
    )


def follow_through(snapshot, tools):
    last = next((r for r in reversed(snapshot["recent"]) if r.get("reflection")), None)
    if not last:
        return None
    ref = last["reflection"]
    prev = {(r["design"], r["method"], r["condition"]) for r in last["observations"]}
    target = ref.get("target")
    past = {r["design"] for r in last["observations"]} | {
        a["choice"] for a in last["actions"] if a["tool"] == "edit_ligand"
    }

    def matches(r):
        if target == "control":
            return r["control"]
        if target == "any_new":
            return not r["control"] and r["design"] not in past
        return r["design"] == target

    measured = [r for r in tools.observations if matches(r) and r["method"] in tools.goal_tests]
    method = ref["next_tool"]
    differences = [
        list(k)
        for r in tools.observations
        if (k := (r["design"], r["method"], r["condition"])) not in prev
    ]
    return dict(
        source=last["id"],
        focus=ref["focus"],
        suggested=method,
        target=target,
        tool_used=any(a["tool"] == method for a in tools.choices),
        successful_measurement=any(r["method"] == method for r in tools.observations),
        target_measured=bool(measured) if target else None,
        matched_uncached_tests=[
            [r["design"], r["method"], r["condition"]]
            for r in tools.observations
            if matches(r) and r["method"] == method and r.get("cached") is False
        ],
        matched_tests=[
            [r["design"], r["method"], r["condition"]]
            for r in tools.observations
            if matches(r) and r["method"] == method
        ],
        new_tests_vs_previous=differences,
    )
