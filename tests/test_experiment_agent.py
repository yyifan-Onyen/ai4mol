"""Offline tests of shared tools, independent decisions and across-episode learning."""

import asyncio
import json
from pathlib import Path

import pytest

from ligand_opt import experiment_agent as agent
from ligand_opt.experiment_tools import ExperimentTools, chemical_menu, objective_measurement
from ligand_opt.mcp_tools import TOOL_NAMES, create_mcp
from ligand_opt.memory_bank import MemoryBank, learn, measurement_key
from ligand_opt.openai_api import ModelError
from ligand_opt.reflection import diagnose
from ligand_opt.session import MolecularSession
from ligand_opt.ternary_tools import TernaryTools


class Script:
    """A test double for the decision model. Production never uses a scripted policy."""

    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []
        self.offers = []

    def choose(self, request, offered, history, remaining):
        self.requests.append(request)
        self.offers.append(offered)
        name, value = next(self.steps)
        if value is None:
            value = offered[name][0]
        return dict(tool=name, choice=value, note="test a comparison"), {}

    def reflect(self, prompt, facts):
        target = next((x for x in facts["targets"] if x not in {"any_new", "control"}), "any_new")
        return dict(
            finding=facts["findings"][0]["id"],
            tool="evaluate_candidate",
            target=target,
            experiment="Measure the design against the original reference.",
        ), {}


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def dock(smiles, task, path, seed):
        calls.append(smiles)
        return dict(status="ok", score=-5 - len(calls), contacts={})

    monkeypatch.setattr(agent, "dock", dock)
    monkeypatch.setattr(agent, "pocket_context", lambda t: {})
    return calls


def test_model_controls_selection_and_repairs_untested_design(tmp_path, task, fake):
    script = Script(
        ("edit_ligand", None),
        ("submit_candidate", "none"),
        ("edit_ligand", None),
        ("evaluate_candidate", "c0000"),
        ("evaluate_candidate", "c0001"),
        ("submit_candidate", "none"),
    )
    # Explicit abstention stops this run. The next run still reads the unresolved proposal.
    (first,) = agent.run_agent(tmp_path, task, "compare", budget=5, policy=script)["rounds"]
    result = agent.run_agent(tmp_path, task, "compare", budget=5, policy=script)
    (second,) = result["rounds"]
    assert len(fake) == 2
    assert first["reflection"]["focus"]["category"] == "agent_choice"
    assert any(f["reason"] == "untested_proposal" for f in first["diagnostics"])
    assert first["advice"] == []
    assert second["memory_read"] == 1 and second["previous"] == [first["episode_id"]]
    assert second["policy_in"] == first["policy_out"] != first["policy_in"]
    assert (
        script.requests[-1]["memory_bank"]["prior_reflection"]["target"]
        == first["examples"][1]["name"]
    )
    assert second["follow_through"]["target_measured"]
    assert len(second["follow_through"]["matched_tests"]) == 1
    assert second["advice"][0]["credit"] > 0
    assert result["review"]["priority"] == [] and not result["experimentally_validated"]


def test_same_tool_wrong_molecule_is_not_a_repair(tmp_path, task, fake):
    script = Script(
        ("edit_ligand", None),
        ("submit_candidate", "none"),
        ("evaluate_candidate", "c0000"),
        ("submit_candidate", "none"),
    )
    agent.run_agent(tmp_path, task, "compare", budget=4, policy=script)
    result = agent.run_agent(tmp_path, task, "compare", budget=4, policy=script)
    follow = result["rounds"][0]["follow_through"]
    assert follow["tool_used"] and follow["successful_measurement"]
    assert not follow["target_measured"] and not follow["matched_tests"]


def test_missing_baseline_is_not_a_negative_example(tmp_path, task, fake):
    script = Script(
        ("edit_ligand", None), ("evaluate_candidate", "c0001"), ("submit_candidate", "c0001")
    )
    result = agent.run_agent(tmp_path, task, "compare", rounds=1, budget=4, policy=script)
    trial = result["rounds"][0]
    assert trial["reflection"]["focus"]["reason"] == "missing_comparison"
    assert not trial["advice"] and result["review"]["recommended"] == "c0001"


def test_review_then_continue_then_select_earlier_candidate(tmp_path, task, fake, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_agent_run import audit

    script = Script(
        ("evaluate_candidate", "c0000"),
        ("edit_ligand", None),
        ("evaluate_candidate", "c0001"),
        ("continue_search", "next_round"),
        ("edit_ligand", None),
        ("evaluate_candidate", "c0002"),
        ("submit_candidate", "c0001"),
    )
    result = agent.run_agent(tmp_path, task, "compare", budget=4, policy=script)
    first, second = result["rounds"]
    assert result["round_limit"] == 5 and result["stop_reason"] == "model_stop"
    assert len(fake) == 3 and len(first["candidates"]) == 2 and len(second["candidates"]) == 3
    assert first["decision"]["decision"] == "continue" and not first["priority"]
    assert first["decision"]["evaluation"]["candidate_id"] == "c0001"
    assert "round_review" not in script.requests[1]  # Reference docking did not end the round.
    assert set(script.offers[3]) == {"submit_candidate", "continue_search"}
    assert script.requests[3]["round_review"]["updated_advice"] == first["advice"]
    assert script.requests[4]["memory_bank"]["prior_decision"] == first["decision"]
    assert script.requests[4]["prior_in_run"] == first["observations"]
    assert second["memory_read"] == 1 and len(second["advice"]) == 2
    assert all(f["reason"] != "no_committed_decision" for f in first["diagnostics"])
    assert result["review"]["recommended"] == "c0001"
    folder = Path(result["output_directory"])
    bank = tmp_path / "runs/memory-bank"
    assert audit(folder, bank)["verified"]
    report = json.loads((folder / "results.json").read_text())
    report["rounds"].pop()
    (folder / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="stopping rule"):
        audit(folder, bank)


def test_five_round_ceiling_and_late_baseline(tmp_path, task, fake):
    from ligand_opt.cli import parser

    assert parser().parse_args(["agent", "crbn_yy1"]).rounds == 5
    assert parser().parse_args(["glue"]).rounds == 5
    steps = []
    for number in range(1, 6):
        if number == 2:
            steps.append(("evaluate_candidate", "c0000"))
        steps.extend(
            [
                ("edit_ligand", None),
                ("evaluate_candidate", f"c{number:04d}"),
                ("continue_search", "next_round") if number < 5 else ("submit_candidate", "none"),
            ]
        )
    script = Script(*steps)
    result = agent.run_agent(tmp_path, task, "compare", policy=script)
    assert len(result["rounds"]) == 5 and result["stop_reason"] == "round_limit"
    assert set(script.offers[-1]) == {"submit_candidate"}
    assert not result["rounds"][0]["advice"]
    assert "hits" not in result["rounds"][0]["observations"][0]
    assert result["rounds"][1]["comparisons"][0]["hits"] == 0
    assert len(result["rounds"][-1]["advice"]) == 5
    assert result["review"]["recommended"] is None


def test_no_measurement_reserves_last_call_for_submission(tmp_path, task, fake):
    script = Script(
        ("get_task_state", "current"), ("edit_ligand", None), ("submit_candidate", "none")
    )
    result = agent.run_agent(tmp_path, task, "compare", budget=3, policy=script)
    assert result["stop_reason"] == "call_limit" and len(result["rounds"]) == 1
    assert not fake and script.offers[-1] == {"submit_candidate": ["none"]}


def test_ternary_round_ignores_controls_auxiliary_failures_and_cache_replays(tmp_path, task, fake):
    class Pair(TernaryTools):
        def __init__(self):
            super().__init__(tmp_path, {}, 2)

        def measure(self, session, folder, name, choice):
            cid, condition = choice.split(":")
            if condition == "307":
                raise RuntimeError("predictor unavailable")
            row = self.candidates[cid]
            if cid != "c0000" and "structure" not in row:
                row["structure"] = dict(method=name)
                for ext in (".sdf", ".cif"):
                    (session.output / (cid + ext)).write_text("earlier structure")
            return dict(
                method=name,
                design=row["name"],
                condition=condition,
                candidate_id=cid,
                control=cid == "c0000",
                hits=0,
                total=3,
                cached=condition == "17",
            )

    script = Script(
        ("edit_ligand", None),
        ("evaluate_candidate", "c0001"),
        ("boltz2", "c0000:17"),
        ("boltz2", "c0001:307"),
        ("boltz2", "c0001:17"),
        ("continue_search", "next_round"),
        ("boltz2", "c0001:17"),
        ("boltz2", "c0001:101"),
        ("submit_candidate", "c0001"),
    )
    result = agent.run_agent(tmp_path, task, "compare", policy=script, plugins=[Pair])
    first, second = result["rounds"]
    assert [i for i, r in enumerate(script.requests) if "round_review" in r] == [5, 8]
    assert first["decision"]["evaluation"]["condition"] == "17"
    assert first["failures"][0]["tool"] == "boltz2"
    assert second["decision"]["evaluation"]["condition"] == "101"
    assert any(f["reason"] == "cached_replay" for f in second["diagnostics"])
    assert second["advice"][0]["conditions"] == 2
    assert (Path(result["output_directory"]) / "c0001.cif").read_text() == "earlier structure"


def make_pair(tmp_path, task):
    session = MolecularSession(task, tmp_path / "pair", "adaptive", 2026, None, None)
    ext = TernaryTools(tmp_path, {}, 0)
    tools = ExperimentTools(session, chemical_menu(task), {"recent": []}, [ext])
    session.initialize(experiment=tools)
    server = create_mcp(session)
    return session, tools, server


def test_one_mcp_registry_and_no_mandatory_first_call(tmp_path, task):
    s, tools, server = make_pair(tmp_path, task)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == set(tools.descriptions)
    assert set(TOOL_NAMES) <= names | set(tools.unavailable)
    assert names.isdisjoint(tools.unavailable)
    assert {
        "boltz2",
        "openfold3",
        "evaluate_candidate",
        "edit_ligand",
        "submit_candidate",
    } <= tools.available().keys()
    assert "local_relax" not in tools.available()
    s.tool("submit_candidate", dict(choice="none", note="insufficient data"))
    assert s.calls == 0 and not tools.observations
    with pytest.raises(ValueError):
        s.tool("get_task_state", dict(choice="current", note="late call"))


def test_unavailable_prediction_and_binary_scores_are_not_ternary_hits(tmp_path, task, monkeypatch):
    s, tools, _ = make_pair(tmp_path, task)
    s.dock = lambda *args: dict(status="ok", score=-7.5, contacts={})
    s.tool("edit_ligand", dict(choice=next(iter(tools.menu)), note="trial"))
    binary = s.tool("evaluate_candidate", dict(choice="c0001", note="dock"))
    assert binary["coverage"]["untested_designs"]
    offered = tools.available()
    monkeypatch.setattr(tools.plugins[0], "measure", lambda *a: tools.plugins[0].charge())
    value = s.tool("boltz2", dict(choice="c0001:17", note="try"))
    assert value["status"] == "unavailable" and value["reason"] == "PredictionBudgetExceeded"
    s.tool("submit_candidate", dict(choice="none", note="no measured support"))
    findings = diagnose(tools, [{"offered": offered}])
    assert {f["category"] for f in findings} == {"workflow"}
    assert not learn([dict(observations=tools.observations)])


def test_rejected_turns_preserve_failure_for_next_run(tmp_path, task, fake):
    output = tmp_path / "run"
    with pytest.raises(ModelError, match="tool_call_budget"):
        agent.run_agent(
            tmp_path,
            task,
            "compare",
            output=output,
            budget=3,
            rounds=1,
            policy=Script(*[("unknown", "bad")] * 3),
        )
    failed = json.loads((output / "round_01" / "episode.json").read_text())
    assert failed["status"] == "failed"
    assert failed["reflection"]["focus"]["reason"] == "action_rejected"
    resumed = agent.run_agent(
        tmp_path, task, "compare", budget=3, rounds=1, policy=Script(("submit_candidate", "none"))
    )
    assert resumed["rounds"][0]["previous"] == [failed["episode_id"]]


def test_memory_integrity_scope_and_dedup(tmp_path):
    bank = MemoryBank(tmp_path, {"goal": "A"})
    obs = dict(design="example", method="test", condition="1", hits=0, total=3)
    record = dict(observations=[obs])
    key = bank.append(record)
    assert bank.append(record) == key
    assert not MemoryBank(tmp_path, {"goal": "B"}).snapshot()["recent"]
    assert learn([record, record]) == learn([record])
    assert learn([record])[0]["credit"] < 0
    path = bank.path / (key + ".json")
    path.write_text(path.read_text().replace('"hits": 0', '"hits": 3'))
    with pytest.raises(ValueError, match="checksum"):
        bank.snapshot()


def test_cache_replay_is_recognized_beyond_recent_history(tmp_path):
    bank = MemoryBank(tmp_path, {"goal": "A"})
    row = dict(design="example", method="predict", condition="1", hits=0, total=3, control=False)
    bank.append(dict(observations=[row]))
    for i in range(7):
        bank.append(dict(observations=[], number=i))
    snapshot = bank.snapshot()
    assert all(not r["observations"] for r in snapshot["recent"])
    known = {measurement_key(r) for r in snapshot["measurements"]}
    assert not objective_measurement(dict(row, cached=True), {"predict"}, known)
    assert objective_measurement(dict(row, cached=True, condition="2"), {"predict"}, known)
    for bad in (dict(row, total=0), dict(row, status="unavailable")):
        assert not objective_measurement(bad, {"predict"}, known)
        assert not learn([dict(observations=[bad])])


def test_different_conditions_are_not_matched_controls(tmp_path, task):
    _, tools, _ = make_pair(tmp_path, task)
    tools.observations = [
        dict(
            method="boltz2",
            condition="17",
            candidate_id="c0001",
            design="A",
            control=False,
            hits=0,
            total=3,
        ),
        dict(
            method="boltz2",
            condition="101",
            candidate_id="c0000",
            design="B",
            control=True,
            total=3,
        ),
        dict(
            method="openfold3",
            condition="default",
            candidate_id="apo",
            design="apo",
            control=True,
            total=5,
            protein_contacts=1,
        ),
    ]
    tools.selection = []
    findings = diagnose(tools, [dict(offered={"boltz2": []})])
    assert any(f["reason"] == "incomplete_support" and f["category"] == "case" for f in findings)
    assert next(f for f in findings if f["reason"] == "missing_comparison")["controls"] == [
        "apo",
        "c0000",
    ]


def test_purpose_labels_preserve_all_options_and_change_with_task():
    from ligand_opt.agent_policy import action_groups

    offered = {
        "predict": ["apo", "c0001:seed"],
        "evaluate_candidate": ["c0001"],
        "edit_ligand": ["new:edit"],
        "submit_candidate": ["none"],
    }
    groups = action_groups(
        dict(
            tests_of_objective=["predict"],
            secondary_tests=["evaluate_candidate"],
            control_ids=["apo"],
        ),
        offered,
    )
    assert groups["secondary_diagnostic"] == {"evaluate_candidate": ["c0001"]}
    assert groups["measure_design"] == {"predict": ["c0001:seed"]}
    assert groups["measure_control"] == {"predict": ["apo"]}
    assert sorted(
        (k, v) for options in groups.values() for k, values in options.items() for v in values
    ) == sorted((k, v) for k, values in offered.items() for v in values)
    other = action_groups(
        dict(tests_of_objective=["evaluate_candidate"], secondary_tests=[], control_ids=["c0000"]),
        offered,
    )
    assert other["measure_design"] == {"evaluate_candidate": ["c0001"]}


def test_conflicting_reflection_text_is_quarantined():
    from ligand_opt.reflection import check_proposal

    methods = ["boltz2", "openfold3"]
    designs = ["F@17", "F@18"]
    assert check_proposal("openfold3", "F@18", "Try Boltz-2 on F@17", methods, designs) == [
        "F@17",
        "boltz2",
    ]
    assert not check_proposal("openfold3", "F@18", "Test F@18 with OpenFold3", methods, designs)


def test_learning_reduces_repetitions_only_after_a_missed_measurement():
    from ligand_opt.agent_policy import allocation_feedback, repetition_cost

    request = dict(tests_of_objective=["score"], secondary_tests=[], control_ids=["reference"])
    actions = [dict(tool="score", choice=f"reference:{seed}") for seed in range(3)]
    miss = dict(status="completed", observations=[], actions=actions)
    measured = dict(method="score", control=False, hits=0, total=1)
    done = dict(miss, observations=[measured])
    assert not allocation_feedback(request, [miss, done])
    request["repetition_without_measurement"] = allocation_feedback(request, [miss])
    assert request["repetition_without_measurement"] == {"measure_control": 2}
    assert not repetition_cost(request, [])
    assert (
        repetition_cost(request, actions)["measure_control"]
        > repetition_cost(request, actions[:1])["measure_control"]
        > 0
    )
    assert not repetition_cost(
        request, actions + [dict(tool="score", choice="new", result=measured)]
    )
    assert not allocation_feedback(request, [dict(miss, failures=[dict(tool="score")])])


@pytest.mark.parametrize("model", ["gpt-5.4-nano", "gpt-5.5"])
@pytest.mark.parametrize("limit", [1, 5])
def test_external_policy_offline_transport_uses_same_live_schema(
    monkeypatch, task, tmp_path, fake, model, limit
):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    from ligand_opt import openai_api

    counter = iter(range(1, 9))

    def reply(client, messages, **kwargs):
        i = next(counter)
        assert kwargs["model"] == model
        usage = NS(prompt_tokens=10, completion_tokens=5)
        if "response_format" in kwargs:
            assert i in (3, 7)
            facts = json.loads(messages[-1]["content"])
            msg = NS(
                content=json.dumps(
                    dict(
                        finding=facts["findings"][0]["id"],
                        tool="evaluate_candidate",
                        target="any_new",
                        experiment="Measure a new design.",
                    )
                )
            )
        else:
            definition = {t["function"]["name"]: t["function"] for t in kwargs["tools"]}
            name, choice = {
                1: ("edit_ligand", None),
                2: ("evaluate_candidate", "c0001"),
                4: ("submit_candidate", "c0001")
                if limit == 1
                else ("continue_search", "next_round"),
                5: ("edit_ligand", None),
                6: ("evaluate_candidate", "c0002"),
                8: ("submit_candidate", "c0001"),
            }[i]
            if i in (4, 8):
                expected = {"submit_candidate"}
                if limit > 1:
                    expected.add("continue_search")
                assert set(definition) == expected
                review = json.loads(messages[-1]["content"])["round_review"]
                assert review["rounds_left"] == limit - i // 4
            if i == 5:
                assert json.loads(messages[-1]["content"])["memory_bank"]["episodes"] == 1
            choices = definition[name]["parameters"]["properties"]["choice"]["enum"]
            choice = choice or choices[0]
            assert definition[name]["strict"] and choice in choices
            call = NS(
                id="id" + str(i),
                type="function",
                function=NS(name=name, arguments=json.dumps(dict(choice=choice, note="test"))),
            )
            msg = NS(tool_calls=[call])
        return NS(id="r" + str(i), model=model, usage=usage, choices=[NS(message=msg)])

    monkeypatch.setattr(openai_api, "client", nullcontext)
    monkeypatch.setattr(openai_api, "complete", reply)
    fork = tmp_path / "comparison"
    result = agent.run_agent(
        tmp_path, task, "test", rounds=limit, budget=4, model=model, memory_root=fork
    )
    assert result["stop_reason"] == ("round_limit" if limit == 1 else "model_stop")
    assert len(result["rounds"]) == (1 if limit == 1 else 2)
    trial = result["rounds"][-1]
    assert (fork / "memory-bank" / result["scope"] / (trial["episode_id"] + ".json")).is_file()
    assert not (tmp_path / "runs" / "memory-bank").exists()
    assert (
        trial["api_usage"]["resolved_model"]
        == trial["reflection"]["usage"]["resolved_model"]
        == model
    )
    assert trial["api_usage"]["requests"] == 4
    assert trial["priority"] == ["c0001"] and len(fake) == len(result["rounds"])
    assert trial["reflection"]["focus"]["reason"] == "missing_comparison"


def test_agent_gpt55_transport_checks_returned_model():
    from types import SimpleNamespace as NS

    from ligand_opt import openai_api as api
    from ligand_opt.cli import parser

    assert parser().parse_args(["agent", "crbn_yy1", "--model", "gpt-5.5"]).model == "gpt-5.5"
    requests = []

    def create(**params):
        requests.append(params)
        return NS(model="gpt-5.5-2026-04-23", choices=[NS(finish_reason="stop")])

    conn = NS(chat=NS(completions=NS(create=create)))
    api.complete(conn, [], model="gpt-5.5", tools=[{"type": "function"}])
    api.complete(conn, [], model="gpt-5.5", response_format={"type": "json_schema"})
    assert [(r["model"], r["reasoning_effort"]) for r in requests] == [
        ("gpt-5.5", "none"),
        ("gpt-5.5", "low"),
    ]
    with pytest.raises(ModelError, match="codex_model_changed"):
        api.complete(conn, [], model="gpt-5.4-nano")
    with pytest.raises(ModelError, match="Only OpenAI"):
        api.complete(conn, [], model="unrecognized")
    assert len(requests) == 3


def test_shorter_smi_label_is_not_a_reflection_conflict():
    from ligand_opt.reflection import check_proposal

    names = ["attach@4:[*]C", "attach@4:[*]C#N", "attach@4:[*]C(=O)N"]
    for target in names:
        assert check_proposal("score", target, "Try " + target, ["score"], names) == []


def test_edit_menu_indices_match_canonical_session(task):
    task.initial_ligand.smiles = "c1ccccc1OCC"
    first = chemical_menu(task)
    task.initial_ligand.smiles = "CCOc1ccccc1"
    assert first == chemical_menu(task)


def test_tied_design_and_cached_replay_are_visible_without_changing_selected_id(task, tmp_path):
    _, tools, _ = make_pair(tmp_path, task)
    example = dict(
        design="A",
        candidate_id="c0001",
        method="boltz2",
        condition="17",
        control=False,
        hits=3,
        total=3,
        cached=True,
    )
    tools.observations = [example, dict(example, design="B", candidate_id="c0002")]
    tools.memory["recent"] = [dict(observations=[example])]
    tools.candidates.update(c0001=dict(name="A"), c0002=dict(name="B"))
    tools.choices = [dict(tool="submit_candidate", choice="c0001", note="A has 3 hits")]
    tools.selection = ["c0001"]
    findings = diagnose(tools, [dict(offered={"boltz2": ["c0001:17", "c0002:17"]})])
    assert [r["design"] for r in findings if r["reason"] == "cached_replay"] == ["A"]
    assert [r["design"] for r in findings if r["reason"] == "unexplained_tie"] == ["B"]
    assert tools.selection == ["c0001"]


def test_reflection_revision_preserves_target_and_tool(tmp_path, task, fake):
    class Inconsistent(Script):
        def reflect(self, prompt, facts):
            value, meta = super().reflect(prompt, facts)
            return dict(value, experiment="use edit_ligand to dock the candidate"), meta

        def revise(self, goal, finding, tool, description, target):
            assert tool == "evaluate_candidate"
            return "Compare the predicted score with the reference.", dict(
                input_tokens=9, output_tokens=6
            )

    script = Inconsistent(("edit_ligand", None), ("submit_candidate", "none"))
    trial = agent.run_agent(tmp_path, task, "compare", rounds=1, budget=4, policy=script)["rounds"][
        0
    ]
    ref = trial["reflection"]
    assert ref["revision"]["original_conflicts"] == ["edit_ligand"]
    assert not ref["conflicts"] and ref["target"] == trial["examples"][1]["name"]
    assert ref["proposed_change"].startswith("Compare") and "edit_ligand" in ref["rejected_note"]
    assert trial["api_usage"]["requests"] == 4


def test_new_condition_refreshes_saved_contact_inspection(task, tmp_path, monkeypatch):
    session, tools, _ = make_pair(tmp_path, task)
    ext = tools.plugins[0]
    session.tool("edit_ligand", dict(choice=next(iter(tools.menu)), note="try a change"))
    assert "inspect_contact_evidence" not in tools.available()

    def observe(session, folder, method, choice):
        cid, condition = choice.split(":")
        ext.contact_records.setdefault(cid, []).append(dict(method=method, condition=condition))
        return dict(
            method=method, condition=condition, control=False, design="fixture", candidate_id=cid
        )

    monkeypatch.setattr(ext, "measure", observe)
    for n, setting in enumerate(["17", "101"], 1):
        session.tool("boltz2", dict(choice="c0001:" + setting, note="check evidence"))
        records = session.tool("inspect_contact_evidence", dict(choice="c0001", note="review"))
        assert len(records["structures"]) == n
        assert "inspect_contact_evidence" not in tools.available()
    assert session.calls == 0
