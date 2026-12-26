"""Run until the model stops or the evaluation-round limit is reached."""

from __future__ import annotations

import csv
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

from .agent_policy import (
    DEFAULT_ROUNDS,
    LOCAL_MODEL,
    REVIEW_DECISION,
    LocalPolicy,
    allocation_feedback,
    drive,
)
from .docking import dock, pocket_context
from .experiment_tools import ExperimentTools, chemical_menu
from .mcp_tools import create_mcp
from .memory_bank import MemoryBank, feedback, fingerprint, learn, proposal
from .openai_api import ModelError, require_agent_model
from .reflection import findings_for, follow_through, reflect
from .session import MolecularSession
from .utils import sha256, utc_now, write_json

VERSION = "ligopt-agent-1"


def episode(session, tools, policy, model, goal, bank, snapshot, budget, number, limit, previous):
    session.initialize(experiment=tools)
    if previous is not None:
        tools.resume(previous)
    visible = snapshot
    if tools.research:
        # History from other runs stays behind a tool. Only this run's own work
        # affects automatic feedback, even if other runs append concurrently.
        current = tools.current_episodes
        visible = dict(
            recent=current, policy=learn(current), episode_ids=[r["id"] for r in current]
        )
        tools.can_continue = number < limit
        readers = [
            p.measurement_history for p in tools.plugins if hasattr(p, "measurement_history")
        ]
        if model is None and readers:
            tools.assay_reader = lambda: [row for read in readers for row in read(snapshot)]
            tools.descriptions["read_experimental_history"] = (
                "Retrieve verified user-reported measurements on demand. Excludes simulations."
            )
    service = create_mcp(session)
    request = dict(
        goal=goal,
        round_number=number,
        round_limit=limit,
        candidates_in_run={k: v["name"] for k, v in tools.candidates.items()},
        prior_in_run=tools.prior,
        tools=tools.descriptions,
        tests_of_objective=sorted(tools.goal_tests),
        secondary_tests=sorted(tools.evaluators - tools.goal_tests),
        control_ids=sorted(tools.control_ids),
        disabled_sources=tools.unavailable,
        calls=budget,
        uncached_prediction_budget=sum(getattr(p, "fresh", 0) for p in tools.plugins),
        memory_bank=feedback(visible),
    )
    if tools.research:
        request.update(research=True)
        request["memory_bank"]["episodes"] = len(snapshot["episode_ids"])
        if tools.notebook:
            request["notebook"] = tools.notebook.copy()
    request["repetition_without_measurement"] = allocation_feedback(request, visible["recent"])
    # Imported measurements stay in the local experiment. They are separate
    # from the in-silico observations used by the credit estimator.
    if model is None and not tools.research:
        for plugin in tools.plugins:
            if source := getattr(plugin, "measurement_history", None):
                tools.measurement_history.extend(source(snapshot))
        if tools.measurement_history:
            request["measurement_history"] = tools.measurement_history
    if not tools.plugins:
        request["docking_objective"] = dict(
            improvement="reference score minus design score. Negative is worse.",
            minimum_improvement=session.task.min_improvement,
            units="kcal/mol",
        )
    write_json(session.output / "memory_before.json", snapshot)
    status = "failed"
    reflection = None
    decision = None

    def review():
        nonlocal reflection
        reflection = reflect(session, tools, model, policy, goal)
        write_json(session.output / "reflection.json", reflection)

    def turn_context(remaining):
        # A rejected model action can use an inference turn without charging an MCP call.
        tools.last_call = remaining == 1
        if not tools.boundary or reflection is not None:
            return None
        review()
        tools.can_continue = number < limit
        # Compute advice on the frozen input plus this round, then append the complete
        # episode exactly once, including the model's subsequent decision.
        message = dict(
            round_review=dict(
                evaluation=tools.boundary,
                reflection=proposal(reflection),
                diagnostics=reflection["findings"],
                comparisons=tools.comparisons,
                updated_advice=learn(
                    [
                        dict(observations=snapshot["measurements"]),
                        dict(observations=tools.observations, comparisons=tools.comparisons),
                    ]
                ),
                rounds_left=limit - number,
                goal=goal,
                decision=REVIEW_DECISION
                if tools.can_continue
                else "Round limit reached. Submit or abstain.",
            )
        )
        write_json(session.output / "round_review.json", message)
        return message

    try:
        try:
            drive(session, service, policy, model, request, budget, turn_context)
        except ModelError as exc:
            if str(exc) == "tool_call_budget" and reflection is None:
                review()
            raise
        if reflection is None:
            # Research mode reflects after the model closes each round.
            review()
        if tools.selection is None and not tools.continuing:
            raise RuntimeError("Missing explicit round decision")
        stop_reason = "model_stop"
        if tools.continuing:
            stop_reason = None
        elif (tools.boundary or (tools.research and tools.last_call)) and number == limit:
            stop_reason = "round_limit"
        elif not tools.boundary and tools.last_call:
            stop_reason = "call_limit"
        decision = dict(
            decision="continue" if tools.continuing else "stop",
            reason=tools.choices[-1]["note"],
            evaluation=tools.boundary,
            stop_reason=stop_reason,
        )
        status = "completed"
    finally:
        session.closed = True
        if reflection is not None:
            for k in ("input_tokens", "output_tokens", "cached_input_tokens"):
                if k in session.api_usage:
                    session.api_usage[k] += reflection["usage"].get(k, 0)
            session.api_usage["requests"] += 1 + int(bool(reflection.get("revision")))
        ids = tools.selection or []
        files = {
            f.name: sha256(f)
            for f in session.output.glob("*")
            if f.is_file()
            and f.name
            in {
                "tool_calls.jsonl",
                "model_turns.jsonl",
                "reflection.json",
                "round_review.json",
                "memory_before.json",
                "agent_input.json",
                "protocol.json",
            }
        }
        record = dict(
            status=status,
            session=session.output.parent.name,
            round=session.output.name,
            model=model or LOCAL_MODEL,
            previous=snapshot["episode_ids"][-1:] or [],
            policy_in=snapshot["policy_sha256"],
            repetition_without_measurement=request["repetition_without_measurement"],
            measurement_history=tools.measurement_history,
            files=files,
            selected=[tools.candidates[cid]["name"] for cid in ids],
            decision=decision,
            observations=tools.observations,
            comparisons=tools.comparisons,
            reflection=reflection,
            diagnostics=findings_for(session, tools),
            examples=[
                {k: row[k] for k in ("name", "candidate_id", "smiles")}
                for row in tools.candidates.values()
            ],
            follow_through=follow_through(visible, tools),
            failures=tools.failures,
            actions=[dict(tool=r["tool"], choice=r["choice"]) for r in tools.choices],
        )
        if tools.research:
            record["research_notes"] = [
                r for r in tools.notebook if r["ref"].startswith(session.output.name + "/")
            ]
            record["memory_retrieved"] = [
                a["choice"] for a in tools.choices if a["tool"] == "memory_examples"
            ]
        episode_id = bank.append(record)
        if tools.research:
            tools.current_episodes.append(dict(id=episode_id, **record))
        updated = bank.snapshot()
        summary = dict(
            **record,
            episode_id=episode_id,
            priority=ids,
            actions_log=tools.choices,
            memory_read=len(snapshot["episode_ids"]),
            policy_out=updated["policy_sha256"],
            advice=updated["policy"],
            api_usage=session.api_usage,
            candidates=list(tools.candidates.values()),
            experimentally_validated=False,
        )
        write_json(session.output / "episode.json", summary)
    return summary


def publish(folder, rounds, execution, protocol):
    """Publish exactly the agent's ordered selection from the last round, including abstention."""
    last = rounds[-1]
    review = dict(
        priority=last["priority"],
        recommended=next(iter(last["priority"]), None),
        conclusion=last["actions_log"][-1]["note"],
        context="计算结果仅供筛选。实际活性与稳定性需另行测量。",
    )
    files = ["review.json", "comparison.csv", "protocol.json", "inputs.json"]
    for item in rounds:
        files.extend([item["round"] + "/" + name for name in (*item["files"], "episode.json")])
    write_json(folder / "review.json", review)
    with (folder / "comparison.csv").open("w", newline="") as f:
        fields = [
            "round",
            "design",
            "candidate_id",
            "method",
            "condition",
            "hits",
            "total",
            "bridges",
            "protein_contacts",
            "binary_vina",
            "problems",
            "cached",
        ]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for item in rounds:
            for row in item["observations"]:
                writer.writerow(dict(round=item["round"], **row))
    for row in last["candidates"]:
        if row.get("structure"):
            origin = next(
                item["round"]
                for item in rounds
                if any(
                    c["candidate_id"] == row["candidate_id"] and c.get("structure")
                    for c in item["candidates"]
                )
            )
            for ext in (".sdf", ".cif"):
                name = row["candidate_id"] + ext
                shutil.copyfile(folder / origin / name, folder / name)
                files.append(name)
    if protocol.get("round_mode") == "research":
        from .research_report import publish_research

        files.extend(publish_research(folder, protocol, rounds, review))
    result = dict(
        status="completed",
        protocol=VERSION,
        execution=execution,
        experiment=False,
        experimentally_validated=False,
        candidates=last["candidates"],
        review=review,
        rounds=rounds,
        round_limit=protocol["rounds"],
        stop_reason=last["decision"]["stop_reason"],
        scope=protocol["scope"],
        artifacts={f: sha256(folder / f) for f in files},
    )
    write_json(folder / "results.json", result)
    return dict(**result, output_directory=str(folder))


def run_agent(
    root: Path,
    task,
    goal,
    output=None,
    *,
    inputs=None,
    plugins=(),
    menu=None,
    baseline="reference",
    model=None,
    progress=None,
    rounds=DEFAULT_ROUNDS,
    budget=10,
    fresh_budget=2,
    policy=None,
    memory_root=None,
    research=False,
    sources=None,
):
    if model is not None:
        require_agent_model(model)
    if not 1 <= rounds <= 10 or not 3 <= budget <= 40 or not 0 <= fresh_budget <= 40:
        raise ValueError("Use 1-10 rounds, 3-40 calls and 0-40 fresh predictions per round")
    if not goal or not goal.strip():
        raise ValueError("Supply a research goal")
    task = task.model_copy(deep=True)
    if menu is None:
        menu = chemical_menu(task)
    if not menu:
        raise ValueError("No feasible proposals for this input")
    task.codex.max_tool_calls = budget
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(output or tempfile.mkdtemp(prefix="agent_", dir=runs)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new experiment directory")
    if inputs:
        shutil.copyfile(inputs, output / "inputs.json")
    else:
        write_json(
            output / "inputs.json",
            dict(
                task=task.model_dump(mode="json", exclude={"codex"}),
                receptor=sha256(task.target.receptor_pdbqt),
                sources=[
                    sha256(f)
                    for f in (
                        task.initial_ligand.reference_sdf,
                        task.target.references,
                        task.target.assays,
                    )
                    if f
                ],
            ),
        )
    identity = dict(
        task_id=task.task_id,
        goal=goal,
        input_hash=sha256(output / "inputs.json"),
        space=fingerprint({k: v.model_dump() for k, v in menu.items()}),
        metrics=[getattr(p, "version", getattr(p, "__name__", type(p).__name__)) for p in plugins],
    )
    if research:
        identity["research"] = "autonomous-v1"
        if sources:
            identity["sources"] = sources.digest
    bank = MemoryBank(runs if memory_root is None else Path(memory_root), identity)
    protocol = dict(
        version=VERSION,
        started=utc_now(),
        **identity,
        scope=bank.scope,
        round_mode="research" if research else "evaluation",
        rounds=rounds,
        budget=budget,
        fresh_budget=fresh_budget,
        execution=model or LOCAL_MODEL,
    )
    write_json(output / "protocol.json", protocol)
    summaries = []
    previous = None
    context = nullcontext(policy) if policy is not None or model else LocalPolicy(output)
    with context as decision_model:
        for i in range(1, rounds + 1):
            snapshot = bank.snapshot()
            if progress:
                progress("agent_round", dict(number=i, memory=len(snapshot["episode_ids"])))
            session = MolecularSession(
                task, output / f"round_{i:02d}", "adaptive", 2026, dock, pocket_context
            )
            tools = ExperimentTools(
                session,
                menu,
                snapshot,
                [factory() for factory in plugins],
                baseline=baseline,
                research=research,
                sources=sources,
            )
            summary = episode(
                session,
                tools,
                decision_model,
                model,
                goal,
                bank,
                snapshot,
                budget,
                i,
                rounds,
                previous,
            )
            summaries.append(summary)
            if progress:
                progress(
                    "memory_saved",
                    dict(
                        number=i,
                        selected=summary["selected"],
                        episode=summary["episode_id"],
                        decision=summary["decision"]["decision"],
                    ),
                )
            if not tools.continuing:
                break
            previous = tools
    return publish(output, summaries, model or LOCAL_MODEL, protocol)
