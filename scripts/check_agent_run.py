"""Audit a saved experiment, its decision trace and input memory without running predictors."""

import argparse
import json
from pathlib import Path

from ligand_opt.experiment_tools import objective_measurement
from ligand_opt.memory_bank import fingerprint, learn, measurement_key, proposal
from ligand_opt.openai_api import mcp_arguments_digest
from ligand_opt.utils import sha256


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def verify_structure_rows(folder, trial, outcome, samples):
    """Reopen raw coordinates and recompute contact metrics, without launching a predictor."""
    from ligand_opt.glue_geometry import atom_names, geometry_metrics
    from ligand_opt.glue_openfold import atom_labels

    info = read(folder / "inputs.json")
    data = Path(info["data"]) if "data" in info else None
    if not data:
        first = Path(samples[0]["path"])
        data = next(p.parent for p in first.parents if p.name == "prepared")
    require(
        sha256(data / "prepared/inputs.json") == sha256(folder / "inputs.json"),
        "Wrong structure inputs",
    )
    molecule = next(r for r in trial["candidates"] if r["candidate_id"] == outcome["candidate_id"])
    naming = atom_labels if outcome["method"] == "openfold3" else atom_names
    recomputed = []
    for saved in samples:
        stats = geometry_metrics(
            Path(saved["path"]), data, info, molecule["smiles"], molecule["site"], naming=naming
        )
        require(all(saved[k] == v for k, v in stats.items()), "Changed measurement")
        recomputed.append(stats)
    counts = {
        threshold: sum(r["geometry_ok"] and r["added_within_A"][threshold] for r in recomputed)
        for threshold in ("3.5", "4.0", "4.5")
    }
    require(counts["4.0"] == outcome["hits"], "Incorrect geometry tally")
    return dict(
        design=outcome["design"],
        method=outcome["method"],
        condition=outcome["condition"],
        total=len(samples),
        valid_contacts_by_cutoff_A=counts,
        added_group_distance_A=[r["added_closest"]["distance_A"] for r in recomputed],
    )


def verify_round(directory, plan, trial, memory, incoming, completed, turns, index, final):
    """Check the evaluation boundary, the advice sent to the model and its actual decision."""
    decision = trial["decision"]
    require(
        incoming["round_number"] == index and incoming["round_limit"] == plan["rounds"],
        "Wrong round context",
    )
    require(bool(completed), "Missing decision")
    known = {measurement_key(row) for row in memory["measurements"]}
    tests = incoming["tests_of_objective"]
    measured = [
        i
        for i, call in enumerate(completed)
        if "method" in call["result"] and objective_measurement(call["result"], tests, known)
    ]
    if measured:
        require(measured == [len(completed) - 2], "Investigation continued past evaluation")
        row = completed[-2]["result"]
        expected = {
            k: row.get(k) for k in ("design", "method", "condition", "candidate_id", "cached")
        }
        require(decision["evaluation"] == expected, "Wrong round evaluation")
        review = read(directory / "round_review.json")["round_review"]
        require(
            "round_review.json" in trial["files"]
            and review["evaluation"] == expected
            and review["reflection"] == proposal(trial["reflection"])
            and review["rounds_left"] == plan["rounds"] - index
            and review["updated_advice"]
            == learn([dict(observations=memory["measurements"]), trial]),
            "Wrong review context",
        )
        expected_tools = {"submit_candidate"}
        if index < plan["rounds"]:
            expected_tools.add("continue_search")
        require(set(turns[-1]["offered"]) == expected_tools, "Wrong choices after review")
    else:
        require(final and decision["evaluation"] is None, "Continued without evaluation")
    action = completed[-1]
    reason = None
    if final:
        reason = "model_stop"
        if measured and index == plan["rounds"]:
            reason = "round_limit"
        elif not measured and len(turns) == plan["budget"]:
            reason = "call_limit"
    require(
        action["tool"] == ("submit_candidate" if final else "continue_search")
        and decision["decision"] == ("stop" if final else "continue")
        and decision["reason"] == action["arguments"]["note"]
        and decision["stop_reason"] == reason
        and (final or not trial["priority"]),
        "Wrong continuation decision",
    )


def audit(folder, bank_root):
    folder = Path(folder).resolve()
    report = read(folder / "results.json")
    plan = read(folder / "protocol.json")
    require(report["protocol"] == plan["version"] == "ligopt-agent-1", "Unsupported protocol")
    require(
        report["scope"] == plan["scope"] and plan["input_hash"] == sha256(folder / "inputs.json"),
        "Changed task",
    )
    research = plan.get("round_mode") == "research"
    adaptive = research or plan.get("round_mode") == "evaluation"
    count = len(report["rounds"])
    require(report["status"] == "completed" and 1 <= count <= plan["rounds"], "Incomplete run")
    if adaptive:
        require(
            report["round_limit"] == plan["rounds"]
            and report["stop_reason"] == report["rounds"][-1]["decision"]["stop_reason"],
            "Changed stopping rule",
        )
    else:
        require(count == plan["rounds"], "Incomplete run")
    require(not report["experimentally_validated"], "Computational run marked validated")
    require(
        {"review.json", "comparison.csv", "protocol.json", "inputs.json"}
        <= set(report["artifacts"]),
        "Missing exports",
    )
    for name, digest in report["artifacts"].items():
        path = folder / name
        require(
            path.resolve().is_relative_to(folder)
            and not path.is_symlink()
            and sha256(path) == digest,
            "Changed artifact " + name,
        )
    if research:
        from ligand_opt.experiment_tools import notebook_entry
        from ligand_opt.research_report import trace_rows

        notebook = []
        require(
            all(r["round"] == f"round_{i:02d}" for i, r in enumerate(report["rounds"], 1)),
            "Wrong research directory",
        )

        require(
            {"research_trace.jsonl", "research_report.md", "research_report.json"}
            <= set(report["artifacts"]),
            "Missing research report",
        )
        events = list(map(json.loads, (folder / "research_trace.jsonl").read_text().splitlines()))
        require(events == list(trace_rows(folder, report["rounds"])), "Changed research trace")
        summary = read(folder / "research_report.json")
        require(
            summary["question"] == plan["goal"]
            and summary["recommendation"] == report["review"]
            and not summary["experimentally_validated"],
            "Invalid research conclusion",
        )
        for category, refs in summary["categories"].items():
            require(
                refs == [r["ref"] for r in events if r["kind"] == category],
                "Incorrect evidence category",
            )
    bank = bank_root / plan["scope"]
    previous = None
    summaries = []
    for i, trial in enumerate(report["rounds"], 1):
        directory = folder / f"round_{i:02d}"
        require(
            trial == read(directory / "episode.json") and trial["round"] == directory.name,
            "Changed episode",
        )
        memory = read(directory / "memory_before.json")
        key = trial["episode_id"]
        require(
            memory["scope"] == plan["scope"] and trial["policy_in"] == memory["policy_sha256"],
            "Wrong policy input",
        )
        require(
            key not in memory["episode_ids"] and len(memory["episode_ids"]) == trial["memory_read"],
            "Memory leakage",
        )
        for row in memory["recent"]:
            require(
                row["id"] in memory["episode_ids"]
                and fingerprint({k: v for k, v in row.items() if k != "id"}) == row["id"],
                "Changed example",
            )
        require(len(key) == 64 and all(c in "abcdef0123456789" for c in key), "Invalid memory ID")
        entry = read(bank / (key + ".json"))["body"]
        require(
            fingerprint(entry) == key and fingerprint(entry["identity"]) == plan["scope"],
            "Changed memory",
        )
        require(
            all(v == trial[k] for k, v in entry.items() if k not in {"identity", "scope"}),
            "Episode differs from memory",
        )
        require(trial["reflection"] == read(directory / "reflection.json"), "Changed reflection")
        incoming = read(directory / "agent_input.json")["task"]
        require(
            incoming["goal"] == plan["goal"]
            and incoming["memory_bank"]["episodes"] == trial["memory_read"],
            "Wrong model input",
        )
        if research:
            require(incoming.get("notebook", []) == notebook, "Invalid working memory")
            require(
                incoming["memory_bank"]["advice"] == learn(report["rounds"][: i - 1]),
                "Advice from outside this run",
            )
        if research and not previous:
            require(
                incoming["memory_bank"] == dict(episodes=trial["memory_read"], advice=[], last=None)
                and not incoming["prior_in_run"]
                and not incoming.get("notebook")
                and not incoming.get("measurement_history")
                and not incoming["repetition_without_measurement"],
                "Prior results in research brief",
            )
        if previous:
            require(
                previous["episode_id"] in memory["episode_ids"], "Previous round absent from memory"
            )
            if trial["previous"] == [previous["episode_id"]]:
                require(previous["policy_out"] == trial["policy_in"], "Broken policy link")
                require(
                    trial["follow_through"]["source"] == previous["episode_id"], "Wrong follow-up"
                )
                prior = incoming["memory_bank"]["prior_reflection"]
                for k in ("focus", "next_tool", "target", "proposed_change"):
                    require(
                        prior.get(k) == previous["reflection"].get(k), "Reflection not transmitted"
                    )
        turns = list(map(json.loads, (directory / "model_turns.jsonl").read_text().splitlines()))
        calls = list(map(json.loads, (directory / "tool_calls.jsonl").read_text().splitlines()))
        require(len(turns) <= plan["budget"] and len(calls) <= len(turns), "Exceeded budget")
        returned = [r for r in turns if r["status"] == "returned"]
        completed = [r for r in calls if "error" not in r["result"]]
        require(len(completed) == len(returned), "Unmatched tool records")
        for decision, call in zip(returned, completed, strict=True):
            tool = call["tool"]
            args = call["arguments"]
            require(
                tool == decision["tool"] and args["choice"] in decision["offered"][tool],
                "Action not offered",
            )
            if research:
                result = call["result"]
                if "arguments" in decision:
                    require(
                        decision["observation_sha256"] == fingerprint(result),
                        "Observation differs from model turn",
                    )
                notebook.append(notebook_entry(directory.name, call["index"], tool, args, result))
                if "protein" in result:
                    require(
                        result["protein"] == args["choice"]
                        and result["catalog_sha256"] == plan["sources"],
                        "Wrong protein or source catalog",
                    )
                    if result.get("status") == "ok":
                        require(result["evidence_id"] == call["index"], "Wrong evidence identifier")
                if tool == "memory_examples":
                    require(
                        any(r["id"].startswith(args["choice"]) for r in memory["recent"]),
                        "Unbound memory reference",
                    )
            if "arguments" in decision:
                require(
                    args == decision["arguments"] and decision["tool_index"] == call["index"],
                    "Changed local action",
                )
            else:
                require(
                    mcp_arguments_digest(tool, args) == decision["mcp_arguments_sha256"],
                    "Changed remote action",
                )
        if research:
            if "research_notes" in trial:
                require(
                    trial["research_notes"]
                    == [note for note in notebook if note["ref"].startswith(directory.name + "/")],
                    "Wrong episode notes",
                )
            final = i == count
            action = completed[-1]
            expected = "submit_candidate" if final else "continue_search"
            require(
                incoming["research"]
                and incoming["round_number"] == i
                and incoming["round_limit"] == plan["rounds"],
                "Wrong research round",
            )
            require(
                action["tool"] == expected
                and trial["decision"]["decision"] == ("stop" if final else "continue")
                and trial["decision"]["reason"] == action["arguments"]["note"]
                and (final or i < plan["rounds"]),
                "Wrong research decision",
            )
            expected_reason = (
                None
                if not final
                else (
                    "model_stop"
                    if len(turns) < plan["budget"]
                    else "round_limit"
                    if i == plan["rounds"]
                    else "call_limit"
                )
            )
            require(
                trial["decision"]["stop_reason"] == expected_reason, "Wrong research stop reason"
            )
            if len(turns) == plan["budget"]:
                expected_tools = {"submit_candidate"}
                if i < plan["rounds"]:
                    expected_tools.add("continue_search")
                require(set(turns[-1]["offered"]) == expected_tools, "Missing terminal decision")
        elif adaptive:
            verify_round(directory, plan, trial, memory, incoming, completed, turns, i, i == count)
        if not adaptive or i == count:
            require(
                returned[-1]["tool"] == "submit_candidate"
                and completed[-1]["arguments"]["choice"] == (",".join(trial["priority"]) or "none"),
                "Changed decision",
            )
        require(
            trial["actions_log"] == [dict(tool=c["tool"], **c["arguments"]) for c in completed],
            "Changed actions",
        )
        observed = {(r["candidate_id"], r["method"], r["condition"]) for r in trial["observations"]}
        require(
            observed
            == {
                (r["candidate_id"], r["method"], r["condition"])
                for c in completed
                if "method" in (r := c["result"])
            },
            "Measurement mismatch",
        )
        structures = 0
        contacts = []
        sample_files = sorted(
            directory.glob("evidence/*/samples.json"), key=lambda p: int(p.parent.name)
        )
        require(
            len(sample_files)
            == sum("valid_geometry" in r or "protein_contacts" in r for r in trial["observations"]),
            "Incomplete structure evidence",
        )
        for path in sample_files:
            samples = read(path)
            for row in samples:
                require(sha256(Path(row["path"])) == row["sha256"], "Changed structure")
                structures += 1
            outcome = read(path.with_name("observation.json"))
            require(
                len(samples) == outcome["total"] and outcome in trial["observations"],
                "Changed samples",
            )
            if "hits" in outcome:
                contacts.append(verify_structure_rows(folder, trial, outcome, samples))
        summaries.append(
            dict(
                round=i,
                calls=len(calls),
                structures=structures,
                contacts=contacts,
                read=trial["memory_read"],
                selected=trial["selected"],
                policy_changed=trial["policy_in"] != trial["policy_out"],
            )
        )
        previous = trial
    require(
        report["review"] == read(folder / "review.json")
        and report["review"]["priority"] == previous["priority"],
        "Final priority changed",
    )
    return dict(run=folder.name, verified=True, rounds=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bank-root", type=Path, help="Directory containing task memory scopes")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.folder, args.bank_root or args.folder.parent / "memory-bank"),
            ensure_ascii=False,
            indent=2,
        )
    )
