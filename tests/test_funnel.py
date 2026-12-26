"""Regression tests for staged candidate selection. Scores here are synthetic."""

import json

import pytest
from rdkit import Chem

from ligand_opt import design, funnel, workflow_replay
from ligand_opt.design_audit import trajectory_index
from ligand_opt.report import build_report
from ligand_opt.utils import write_json


def simulate(monkeypatch, task, output, scenario, strategy="funnel", budget=None, **options):
    def prepared(identifier, root):
        return task, dict(name="mock", site="reference", seed_source="reference", source="example")

    steps = []
    searches = []
    comparisons = []

    def dock(smiles, task, path, seed):
        folder = path.parent.name
        assert (
            seed
            == {
                "candidates": 2026,
                "selection": 2030,
                "trial_1": 2027,
                "trial_2": 2028,
                "trial_3": 2029,
            }[folder]
        )
        cid = path.name
        path.mkdir(parents=True)
        mol = Chem.MolFromSmiles(smiles)
        pose = path / "best.sdf"
        pose.write_text(Chem.MolToMolBlock(mol))
        baseline = cid == "c0000"
        failed = False
        score = -7
        if not baseline:
            if folder == "candidates":
                searches.append(cid)
                score = -6 if scenario == "no_pass" else -9 + 0.1 * len(searches)
                failed = scenario == "all_failed" or (
                    scenario == "one_failed" and len(searches) == 1
                )
            elif folder == "selection":
                comparisons.append(cid)
                failed = scenario == "broken"
                score = -6 if scenario == "reject" or len(comparisons) == 1 else -8
            else:
                score = -6 if scenario == "review_miss" and seed == 2028 else -8
        result = (
            dict(status="failed", error="fixture")
            if failed
            else dict(status="ok", pose_sdf=str(pose), score=score, scoring_function="vina")
        )
        if scenario == "ranked":
            result["contacts"] = {
                "ligand_atom_geometry": [
                    dict(
                        ligand_atom_index=a.GetIdx(),
                        element=a.GetSymbol(),
                        nearest_distance_angstrom=3.4 + a.GetIdx() / 8,
                        protein_heavy_atoms_within_4A=1,
                    )
                    for a in mol.GetAtoms()
                ]
            }
        if scenario in {"geometry", "wrong_pose"}:
            result["contacts"] = {"distance_contacts": []}
            saved = mol if scenario == "geometry" else Chem.MolFromSmiles("N")
            (path / "poses.sdf").write_text(Chem.MolToMolBlock(saved) + "$$$$\n")
        write_json(
            path / "request.json",
            dict(task=task.model_dump(mode="json"), seed=seed + 1, smiles=smiles),
        )
        write_json(path / "docking.json", result)
        return result

    monkeypatch.setattr(design, "prepared", prepared)
    monkeypatch.setattr(design, "pocket_context", lambda _: {"residues_in_box": ["x"]})
    monkeypatch.setattr(design, "dock", dock)
    monkeypatch.setattr(workflow_replay, "dock", dock)
    res = design.run_design(
        "1IEP",
        output,
        progress=steps.append,
        root=output.parent,
        **options,
        strategy=strategy,
        search_dockings=budget if strategy == "iterative" or scenario == "wide" else 9,
    )
    if strategy == "iterative":
        rounds = res["report"]["funnel"]["rounds"]
        assert steps[steps.index("search") :] == [
            "search",
            *[f"round_{r['number']}" for r in rounds],
            "selection",
            "review",
            "report",
            "completed",
        ]
        return res, searches, comparisons
    assert steps[-7:] == [
        "search",
        "pool",
        "shortlist",
        "selection",
        "review",
        "report",
        "completed",
    ]
    return res, searches, comparisons


@pytest.mark.parametrize("scenario", ["pass", "no_pass", "reject", "review_miss", "one_failed"])
def test_frozen_funnel(monkeypatch, task, tmp_path, scenario):
    out = tmp_path / "staged"
    data, first, extra = simulate(monkeypatch, task, out, scenario)
    report = data["report"]
    f = report["funnel"]
    assert report["method"] == "funnel"
    assert f["proposed"] == f["eligible"] + f["invalid"] + f["duplicates"] + f["constraints"]
    assert f["eligible"] > len(first) == 8
    assert [v["id"] for v in f["shortlist"]] == first
    assert len(extra) == (0 if scenario == "no_pass" else 3)
    assert f["selection_dockings"] == (len(extra) + 1 if extra else 0)
    assert data["total_dockings"] == 9 + f["selection_dockings"] + data["review_dockings"]
    assert (
        f["chosen"]
        == report["selected"]
        == ("c0000" if scenario in {"no_pass", "reject"} else extra[1])
    )
    assert sum(v["score"] is None for v in f["shortlist"]) == int(scenario == "one_failed")
    assert sum(c["error"] for c in report["calls"]) == int(scenario == "one_failed")
    assert 2030 not in {t["seed"] for t in report["review"]["trials"]}
    assert trajectory_index(out)["all_score_checks_passed"] is (scenario in {"pass", "one_failed"})
    assert (
        "selection_loss" not in json.loads((out / "run/failure_credit.json").read_text())["counts"]
    )
    events = list(map(json.loads, (out / "run/trajectory.jsonl").read_text().splitlines()))
    latest = {v["candidate_id"]: v for v in events}
    assert sum(v["status"] == "not_shortlisted" for v in latest.values()) == f["eligible"] - 8
    assert not any(v["status"] == "pending" for v in latest.values())
    assert build_report(out / "run") == report
    assert "smiles" not in (out / "report.json").read_text()
    if extra:
        p = out / "run/selection" / extra[0] / "request.json"
        original = json.loads(p.read_text())
        write_json(p, {**original, "seed": 2028})
        with pytest.raises(ValueError, match="Worker record"):
            build_report(out / "run")
        write_json(p, original)
    write_json(out / "run/funnel.json", {**f, "eligible": 99})
    with pytest.raises(ValueError, match="checksum"):
        build_report(out / "run")


@pytest.mark.parametrize("scenario", ["broken", "all_failed"])
def test_incomplete_comparisons_do_not_submit(monkeypatch, task, tmp_path, scenario):
    out = tmp_path / "staged"
    with pytest.raises(RuntimeError, match="failed"):
        simulate(monkeypatch, task, out, scenario)
    assert json.loads((out / "run/summary.json").read_text())["status"] == "failed"
    assert not (out / "report.json").exists()
    assert not (out / "run/review").exists()


def test_no_eligible_challengers_and_deterministic_ties(tmp_path, monkeypatch, task):
    task.constraints.min_similarity = 1
    data, first, extra = simulate(monkeypatch, task, tmp_path / "empty", "no_pass")
    assert first == extra == []
    assert data["report"]["funnel"]["eligible"] == 0
    assert data["total_dockings"] == 4
    assert funnel.finalists(
        funnel.plan(42, 9), {"c0003": -7.5, "c0002": -7.5, "c0001": None}, -7, 0.5
    ) == ["c0002", "c0003"]


def test_default_staged_budget_and_nested_shortlists(tmp_path, monkeypatch, task):
    normal, wide, _ = simulate(monkeypatch, task, tmp_path / "normal", "wide")
    compact, small, _ = simulate(monkeypatch, task, tmp_path / "compact", "pass")
    assert len(wide) == 16 and wide[:8] == small
    assert normal["report"]["funnel"]["proposed"] == compact["report"]["funnel"]["proposed"]
    assert normal["total_dockings"] <= 17 + 4 + 6


@pytest.mark.parametrize("scenario", ["pass", "review_miss", "one_failed", "reject"])
def test_multi_round_keeps_earlier_scores_and_checks_lineage(monkeypatch, task, tmp_path, scenario):
    path = tmp_path / "multi"
    design_data, scores, comparison = simulate(monkeypatch, task, path, scenario, "iterative")
    report = design_data["report"]
    f = report["funnel"]
    assert report["method"] == "iterative"
    assert f["edit_caps"] == [32, 20, 12]
    assert f["dock_caps"] == [8, 5, 3]
    rounds = f["rounds"]
    assert [len(row["picked"]) for row in rounds] == [8, 5, 3]
    assert [x["id"] for r in rounds for x in r["picked"]] == scores
    start = int(scenario == "one_failed")
    assert rounds[1]["parents"] == scores[start : start + 2]
    assert rounds[2]["parents"] == scores[8:10]
    assert comparison == scores[start : start + 3]
    assert f["chosen"] == ("c0000" if scenario == "reject" else comparison[1])
    assert trajectory_index(path)["all_score_checks_passed"] is (scenario in {"pass", "one_failed"})
    decisions = path / "run/decisions.jsonl"
    rows = list(map(json.loads, decisions.read_text().splitlines()))
    next(r for r in rows if r["stage"] == "round_result")["picked"][0]["parent"] = "c0003"
    decisions.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Round decisions"):
        build_report(path / "run")


def test_round_stop_and_small_budget(monkeypatch, task, tmp_path):
    data, first, _ = simulate(monkeypatch, task, tmp_path / "small", "pass", "iterative", 2)
    assert len(first) == 1
    assert len(data["report"]["funnel"]["rounds"]) == 1
    task.constraints.min_similarity = 1
    data, first, _ = simulate(monkeypatch, task, tmp_path / "none", "pass", "iterative")
    assert not first and data["report"]["funnel"]["rounds"][0]["leader"] is None
    assert data["report"]["selected"] == "c0000"
    assert data["total_dockings"] == 4


@pytest.mark.parametrize("scenario", ["broken", "all_failed"])
def test_round_failure_does_not_create_a_result(monkeypatch, task, tmp_path, scenario):
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed"):
        simulate(monkeypatch, task, out, scenario, "iterative")
    assert not (out / "report.json").exists()


def test_later_empty_pools_draw_unused_molecules_only(monkeypatch, task, tmp_path):
    from ligand_opt import rounds

    parent = Chem.MolToSmiles(Chem.MolFromSmiles(task.initial_ligand.smiles))
    monkeypatch.setattr(rounds, "edits", lambda s: funnel.edits(s) if s == parent else [])
    out = tmp_path / "earlier"
    data, first, _ = simulate(monkeypatch, task, out, "pass", "iterative")
    history = data["report"]["funnel"]["rounds"]
    assert len(first) == len(set(first)) == 16
    assert [r["proposed"] for r in history] == [32, 0, 0]
    assert all(x["origin"] == 1 and x["parent"] == "c0000" for r in history for x in r["picked"])
    assert [r["remaining"] for r in history] == [history[0]["eligible"] - k for k in (8, 13, 16)]
    assert build_report(out / "run") == data["report"]


def test_round_budget_conserved_across_cli_range():
    for evaluations in range(2, 21):
        f = funnel.plan(2026, evaluations, "iterative")
        a, b, c = f["dock_caps"]
        assert a >= b >= c >= 0
        assert a + b + c + 1 == evaluations
        assert sum(f["edit_caps"]) == f["proposal_cap"]


@pytest.mark.parametrize("scenario", ["geometry", "wrong_pose"])
def test_iterative_ledger_reads_after_lock(monkeypatch, task, tmp_path, scenario):
    from test_design_tools import archives

    archives(task, tmp_path)
    path = tmp_path / "with_evidence"
    data, _, _ = simulate(monkeypatch, task, path, scenario, "iterative")
    coverage = data["tool_coverage"]
    assert coverage["registered"] == 18
    assert "read_bindingdb" in coverage["unavailable"]
    assert coverage["called"] == coverage["enabled"] == 17
    assert coverage["successful"] == 17 - int(scenario == "wrong_pose")
    assert coverage["failed_only"] == (
        ["inspect_pose_agreement"] if scenario == "wrong_pose" else []
    )
    assert data["selection_review"]["candidate_id"] == data["report"]["selected"]
    decisions = [
        json.loads(row)["stage"] for row in (path / "run/decisions.jsonl").read_text().splitlines()
    ]
    assert decisions.index("lock_selection") < decisions.index("retrieve_evidence")
    assert decisions.index("selection_review") < decisions.index("final_selection")
    assert len(data["selection_review"]["evidence_ids"]) == 7
    assert "D2" not in (path / "run/assay_evidence.json").read_text()
    assert "value_nm" not in (path / "report.json").read_text()
    assert build_report(path / "run") == data["report"]
    disabled, _, _ = simulate(
        monkeypatch, task, tmp_path / "off", scenario, "iterative", no_evidence=True
    )
    assert disabled["tool_coverage"]["enabled"] == 10
    assert set(disabled["tool_coverage"]["unavailable"].values()) == {"disabled"}
    assert disabled["report"]["funnel"] == data["report"]["funnel"]


def test_immutable_ranking_inside_three_round_funnel(monkeypatch, task, tmp_path):
    from ligand_opt.chemistry import assess
    from ligand_opt.edit_policy import make_policy

    policy = make_policy("3" * 64)
    name = tmp_path / "advice.json"
    write_json(name, policy)
    root = tmp_path / "ranked"
    data, first, _ = simulate(monkeypatch, task, root, "ranked", "iterative", edit_policy=name)
    run = root / "run"
    funnel = data["report"]["funnel"]
    assert funnel["edit_policy_sha256"] == policy["sha256"]
    assert [len(r["picked"]) for r in funnel["rounds"]] == [8, 5, 3]
    assert len(set(first)) == 16
    assert funnel["selection_seed"] == 2030 and funnel["duplicates"] == funnel["constraints"] == 0
    records = {
        r["candidate_id"]: r
        for r in map(json.loads, (run / "trajectory.jsonl").read_text().splitlines())
    }
    assert len({r["smiles"] for r in records.values()}) == len(records)
    for row in records.values():
        assert assess(row["smiles"], task.initial_ligand.smiles, task.constraints)["feasible"]
    assert trajectory_index(root) == json.loads((root / "trajectory_index.json").read_text())
    write_json(run / "edit_policy.json", make_policy("4" * 64))
    with pytest.raises(ValueError, match="selection plan"):
        build_report(run)
    write_json(run / "edit_policy.json", policy)
    path = run / "candidates/c0000/docking.json"
    edited = json.loads(path.read_text())
    edited["contacts"]["ligand_atom_geometry"][0]["nearest_distance_angstrom"] += 1
    write_json(path, edited)
    with pytest.raises(ValueError, match="parent geometry"):
        build_report(run)


def test_ranked_pool_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="requires --strategy iterative"):
        design.run_design("1IEP", tmp_path / "absent", edit_policy=tmp_path / "policy.json")
    assert not (tmp_path / "absent").exists()
