"""Exercise the real MCP registry with small local fixtures and deterministic test policies."""

import json
from pathlib import Path

import pytest

from ligand_opt import experiment_agent
from ligand_opt.pair_references import LOOKUPS, ProteinSources
from ligand_opt.ternary_tools import TernaryTools


class Policy:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.seen = []

    def choose(self, request, offered, history, remaining):
        self.seen.append((request, offered, list(history)))
        name, value = next(self.actions)
        assert name in offered
        value = value or offered[name][0]
        assert value in offered[name]
        return dict(
            tool=name, choice=value, note="Test this hypothesis against a recorded observation."
        ), {}

    def reflect(self, instructions, facts):
        assert "notebook" in facts
        return dict(
            finding=facts["findings"][0]["id"],
            tool="inspect_ligand",
            target="control",
            experiment="Review the current scaffold.",
        ), {}


@pytest.fixture
def research(tmp_path, task, monkeypatch):
    def dock(*args):
        return dict(status="ok", score=-7.5, contacts={})

    monkeypatch.setattr(experiment_agent, "dock", dock)
    raw = tmp_path / "raw"
    raw.mkdir()
    sources = ProteinSources(tmp_path, {})
    for name, spec in sources.catalog.items():
        acc = spec["accession"]
        content = {
            "primaryAccession": acc,
            "uniProtkbId": name + "_HUMAN",
            "organism": {"scientificName": "Homo sapiens", "taxonId": 9606},
            "genes": [{"geneName": {"value": name}}],
            "sequence": {"value": "ABC"},
            "comments": [{"commentType": "FUNCTION", "texts": [{"value": "hidden " + name}]}],
            "uniProtKBCrossReferences": [
                {
                    "database": "PDB",
                    "id": spec["pdb"],
                    "properties": [{"key": "Chains", "value": "A=1-3"}],
                },
                {"database": "STRING", "id": spec["string"]["url"].split("/")[-1]},
            ],
        }
        (raw / (acc + ".json")).write_text(json.dumps(content))
    (raw / "af.json").write_text(
        json.dumps([{"uniprotAccession": "P25490", "entryId": "fake", "globalMetricValue": 10.5}])
    )

    def run(policy, **kw):
        return experiment_agent.run_agent(
            tmp_path,
            task,
            TernaryTools.goal,
            policy=policy,
            research=True,
            sources=sources,
            baseline="LWK",
            **kw,
        )

    return run


def test_lookup_matrix_and_unprompted_stop(research, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_agent_run import audit

    actions = [(tool, name) for tool in LOOKUPS for name in ["YY1", "CRBN"]]
    policy = Policy(*actions, ("submit_candidate", "none"))
    report = research(policy, budget=len(actions) + 2)
    assert report["stop_reason"] == "model_stop" and len(report["rounds"]) == 1
    request, offered, history = policy.seen[0]
    assert not history and request["goal"] == TernaryTools.goal
    assert all(set(offered[name]) == {"CRBN", "YY1"} for name in LOOKUPS)
    assert {
        "edit_ligand",
        "inspect_ligand",
        "read_uniprot_record",
        "submit_candidate",
    } <= offered.keys()
    for hidden in [
        "7U8F",
        "Q96SW2",
        "P25490",
        "1UBD",
        "hidden",
        "zinc finger",
        "4 Å",
        "F@19",
        "50070114",
        "50549806",
    ]:
        assert hidden not in json.dumps(request, ensure_ascii=False)
    folder = Path(report["output_directory"])
    assert audit(folder, tmp_path / "runs/memory-bank")["verified"]
    events = [json.loads(row) for row in (folder / "research_trace.jsonl").read_text().splitlines()]
    for (tool, name), event in zip(actions, events[:-1], strict=True):
        assert event["tool"] == tool and event["observation"]["protein"] == name
        assert event["decision"] and event["observation"]["status"] == "ok"
        assert event["observation"]["evidence_id"] and event["observation"]["url"].startswith(
            "https://"
        )
    assert len(report["rounds"][0]["actions"]) == len(actions) + 1
    body = json.loads((folder / "research_report.json").read_text())
    assert len(body["categories"]["prediction"]) == 4
    assert len(body["categories"]["knowledge"]) == 4
    assert len(body["categories"]["historical_assay"]) == 1
    assert len(body["categories"]["no_records"]) == 1
    assert not body["categories"]["experiment"]
    assert not body["experimentally_validated"]
    assert body["coverage"]["evaluated"] == 0
    assert not report["rounds"][0]["advice"]
    markdown = (folder / "research_report.md").read_text()
    assert "BindingDB 历史测量" in markdown and "BDBM50070114" in markdown
    assert "YY1 / BindingDB" in markdown and "不能推断无活性" in markdown


def test_bindingdb_follows_the_agents_decision_and_stays_out_of_scoring(research):
    policy = Policy(
        ("inspect_ligand", "c0000"),
        ("read_bindingdb", "CRBN"),
        ("continue_search", "next_round"),
        ("read_bindingdb", "YY1"),
        ("submit_candidate", "none"),
    )
    trial = research(policy, budget=3)
    assert "50070114" not in json.dumps(policy.seen[:2])
    request = policy.seen[3][0]
    note = request["notebook"][1]
    assert note["tool"] == "read_bindingdb" and note["choice"] == "CRBN"
    assert note["historical_measurements"][0]["monomer_id"] == "50070114"
    assert not request["prior_in_run"] and not request["memory_bank"]["advice"]
    assert not trial["experimentally_validated"]
    assert all(not r["observations"] and not r["failures"] for r in trial["rounds"])


def test_bindingdb_respects_disabled_evidence(research, task):
    task.codex.evidence_mode = "off"
    policy = Policy(("inspect_ligand", "c0000"), ("submit_candidate", "none"))
    research(policy)
    assert all("read_bindingdb" not in offered for _, offered, _ in policy.seen)


def test_research_history_is_opt_in_but_run_feedback_travels(research, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_agent_run import audit

    first = research(
        Policy(
            ("edit_ligand", None), ("evaluate_candidate", "c0001"), ("submit_candidate", "c0001")
        )
    )
    policy = Policy(
        ("get_task_state", "current"),
        ("memory_examples", None),
        ("continue_search", "next_round"),
        ("read_uniprot_record", "YY1"),
        ("submit_candidate", "none"),
    )
    second = research(policy, budget=3)
    assert len(second["rounds"]) == 2
    initial = policy.seen[0][0]
    assert initial["memory_bank"] == dict(episodes=1, advice=[], last=None)
    assert not initial.get("notebook") and not initial["prior_in_run"]
    assert first["rounds"][0]["selected"][0] not in json.dumps(initial)
    state = policy.seen[1][2][-1]["result"]
    assert "target" not in state and "task" not in state
    lookup = policy.seen[2][2][-1]["result"]
    assert lookup["selected"] == first["rounds"][0]["selected"]
    assert policy.seen[3][0]["memory_bank"]["prior_reflection"]["next_tool"] == "inspect_ligand"
    assert not policy.seen[3][0]["memory_bank"]["advice"]
    assert set(policy.seen[2][1]) == {"continue_search", "submit_candidate"}
    assert audit(Path(second["output_directory"]), tmp_path / "runs/memory-bank")["verified"]


def test_evaluations_do_not_force_review_or_submission(research):
    policy = Policy(
        ("edit_ligand", None),
        ("evaluate_candidate", "c0001"),
        ("read_pdb_entry", "CRBN"),
        ("continue_search", "next_round"),
        ("inspect_ligand", "c0001"),
        ("evaluate_candidate", "c0000"),
        ("submit_candidate", "c0001"),
    )
    result = research(policy, budget=4, rounds=2)
    assert "read_pdb_entry" in policy.seen[2][1] and "round_review" not in policy.seen[2][0]
    assert "continue_search" not in policy.seen[4][1]
    assert result["review"]["recommended"] == "c0001"
    assert result["rounds"][1]["comparisons"][0]["improvement"] == 0
    path = Path(result["output_directory"])
    assert json.loads((path / "research_report.json").read_text())["evidence_by_candidate"][
        "c0001"
    ] == ["R1.2"]


def test_source_mismatch_does_not_become_evidence(tmp_path, research):
    (tmp_path / "raw/Q96SW2.json").write_bytes((tmp_path / "raw/P25490.json").read_bytes())
    policy = Policy(("read_uniprot_record", "CRBN"), ("submit_candidate", "none"))
    result = research(policy)
    observation = policy.seen[1][2][0]["result"]
    assert observation["status"] == "unavailable" and "evidence_id" not in observation
    assert result["rounds"][0]["failures"][0]["choice"] == "CRBN"
    assert not result["rounds"][0]["advice"]


def test_no_forced_measurement_and_five_round_limit(research):
    actions = []
    for i in range(5):
        actions.extend(
            [
                ("get_task_state", "current"),
                ("inspect_ligand", "c0000"),
                ("continue_search", "next_round") if i < 4 else ("submit_candidate", "none"),
            ]
        )
    policy = Policy(*actions)
    result = research(policy, budget=3)
    assert result["stop_reason"] == "round_limit" and len(result["rounds"]) == 5
    assert set(policy.seen[-1][1]) == {"submit_candidate"}
    assert all(not trial["observations"] and trial["reflection"] for trial in result["rounds"])


def test_gpt_tool_and_reflection_path_without_network(research, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace as Obj

    from ligand_opt import openai_api

    calls = iter(
        [("read_pdb_entry", "YY1"), ("read_uniprot_record", "CRBN"), ("submit_candidate", "none")]
    )

    def reply(client, messages, **kw):
        i = len(messages)
        assert kw["model"] == "gpt-5.5"
        if "response_format" in kw:
            facts = json.loads(messages[-1]["content"])
            msg = Obj(
                content=json.dumps(
                    dict(
                        finding=facts["findings"][0]["id"],
                        tool="inspect_ligand",
                        target="control",
                        experiment="Review the scaffold.",
                    )
                )
            )
        else:
            name, choice = next(calls)
            tools = {r["function"]["name"]: r["function"] for r in kw["tools"]}
            if i == 2:
                assert "Q96SW2" not in str(messages)
                assert all(
                    set(tools[k]["parameters"]["properties"]["choice"]["enum"]) == {"CRBN", "YY1"}
                    for k in LOOKUPS
                )
                assert "read_experimental_history" not in tools
            if i == 4:
                assert json.loads(messages[-1]["content"])["protein"] == "YY1"
            assert choice in tools[name]["parameters"]["properties"]["choice"]["enum"]
            call = Obj(
                id=f"id{i}",
                type="function",
                function=Obj(name=name, arguments=json.dumps(dict(choice=choice, note="test"))),
            )
            msg = Obj(tool_calls=[call])
        return Obj(
            id=f"r{i}",
            model=kw["model"],
            usage=Obj(prompt_tokens=10, completion_tokens=5),
            choices=[Obj(message=msg)],
        )

    monkeypatch.setattr(openai_api, "client", nullcontext)
    monkeypatch.setattr(openai_api, "complete", reply)
    result = research(None, budget=3, model="gpt-5.5")
    assert result["rounds"][0]["api_usage"]["requests"] == 4
    assert not result["experimentally_validated"]
    assert (Path(result["output_directory"]) / "research_trace.jsonl").is_file()


def test_report_separates_missing_results_from_replayed_predictions(tmp_path):
    from ligand_opt.research_report import publish_research

    rd = tmp_path / "round_01"
    rd.mkdir()
    (rd / "agent_input.json").write_text(
        json.dumps({"task": {"tests_of_objective": ["openfold3"]}})
    )
    measured = dict(
        candidate_id="c0001",
        method="openfold3",
        condition="default",
        control=False,
        cached=True,
        design="sample-A",
        hits=0,
        total=5,
    )
    missing = dict(status="unavailable", reason="PredictionBudgetExceeded")
    rows = [
        ("openfold3", "c0001", measured),
        ("openfold3", "c0001", measured),
        ("openfold3", "c0002", missing),
        ("submit_candidate", "none", {}),
    ]
    (rd / "tool_calls.jsonl").write_text(
        "".join(
            json.dumps(
                dict(index=i, tool=tool, arguments=dict(choice=choice, note="test"), result=result)
            )
            + "\n"
            for i, (tool, choice, result) in enumerate(rows, 1)
        )
    )
    designs = [
        dict(candidate_id=f"c000{i}", name="sample-" + name) for i, name in enumerate("ABC", 1)
    ]
    trial = dict(round=rd.name, selected=[], candidates=designs, reflection={})
    review = dict(priority=[], conclusion="insufficient evidence", context="test")
    publish_research(tmp_path, dict(goal="test", execution="fixture"), [trial], review)
    report = json.loads((tmp_path / "research_report.json").read_text())
    assert report["coverage"] == dict(
        proposed=3,
        attempted=2,
        evaluated=1,
        measurements=2,
        distinct_conditions=1,
        cached=2,
        unavailable=1,
    )
    assert report["candidates"][0]["direct_tests"] == ["R1.1", "R1.2"]
    assert report["candidates"][1]["unavailable_tests"] == ["R1.3"]
    assert report["candidates"][2]["unavailable_tests"] == []
