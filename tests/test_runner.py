import json

import pytest

from ligand_opt import runner
from ligand_opt.models import Edit


def proposal(index=0):
    return Edit(operation="attach", atom_index=index, fragment_smiles="[*]F", rationale="test")


@pytest.fixture
def fake_dock(monkeypatch):
    calls = []

    def implementation(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        pose = directory / "best.sdf"
        pose.write_text("mock pose used only by harness unit tests\n")
        calls.append(smiles)
        return {
            "status": "ok",
            "score": -5 - len(calls),
            "pose_sdf": str(pose),
            "wall_seconds": 0.01,
            "contacts": {},
        }

    monkeypatch.setattr(runner, "dock", implementation)
    monkeypatch.setattr(runner, "pocket_context", lambda task: {})
    return calls


def test_initial_and_candidates_share_one_docking_budget(task, tmp_path, monkeypatch, fake_dock):
    monkeypatch.setattr(runner, "enumerate_edits", lambda smiles, seed: [proposal()])
    result = runner.run_task(task, tmp_path / "run")
    assert len(fake_dock) == result["docking_evaluations"] == 2
    assert result["computational_success"]
    assert result["improvement_kcal_mol"] == 1
    assert not result["experimentally_validated"]


def test_initial_only_budget_does_not_report_an_edit_step(task, tmp_path, fake_dock):
    task.budget.max_docking_evaluations = 1
    result = runner.run_task(task, tmp_path / "run")
    assert result["docking_evaluations"] == 1
    assert result["proposals"] == 0
    assert result["steps"] == 0
    assert result["stopping_reason"] == "docking_budget"
    assert (tmp_path / "run/source_snapshot/runner.py").exists()


def test_failed_dockings_consume_budget(task, tmp_path, monkeypatch, fake_dock):
    underlying = runner.dock

    def failing(smiles, task, directory, seed):
        if fake_dock:
            fake_dock.append(smiles)
            return {"status": "failed", "error": "docking_timeout", "wall_seconds": 1}
        return underlying(smiles, task, directory, seed)

    monkeypatch.setattr(runner, "dock", failing)
    monkeypatch.setattr(runner, "enumerate_edits", lambda smiles, seed: [proposal()])
    result = runner.run_task(task, tmp_path / "run")
    assert result["docking_evaluations"] == 2
    assert result["successful_dockings"] == 1
    assert not result["computational_success"]


def test_invalid_proposals_cannot_bypass_proposal_budget(task, tmp_path, monkeypatch, fake_dock):
    task.budget.max_proposals = 3
    monkeypatch.setattr(runner, "enumerate_edits", lambda smiles, seed: [proposal(999)] * 100)
    result = runner.run_task(task, tmp_path / "run")
    assert result["proposals"] == 3
    assert result["docking_evaluations"] == 1
    assert len(fake_dock) == 1


def test_constraint_failures_do_not_trigger_docking(task, tmp_path, monkeypatch, fake_dock):
    task.constraints.max_mw = 1
    monkeypatch.setattr(runner, "enumerate_edits", lambda smiles, seed: [proposal()])
    result = runner.run_task(task, tmp_path / "run")
    assert result["docking_evaluations"] == 1
    assert result["best_smiles"] is None
    assert not result["computational_success"]


def test_api_failure_is_preserved_without_leaking_credentials(
    task, tmp_path, monkeypatch, fake_dock
):
    import ligand_opt.planner

    secret = "sk-test-THIS_IS_A_FAKE_SECRET"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    class FailingPlanner:
        def __init__(self, model):
            pass

        def propose(self, *args):
            raise RuntimeError("Request failed with " + secret)

    monkeypatch.setattr(ligand_opt.planner, "OpenAIPlanner", FailingPlanner)
    path = tmp_path / "run"
    result = runner.run_task(task, path, method="openai")
    assert result["status"] == "failed"
    assert not result["computational_success"]
    assert result["api_usage"]["requests"] == 1
    for filename in ("summary.json", "error.json", "protocol.json", "trajectory.jsonl"):
        assert secret not in (path / filename).read_text()
    assert json.loads((path / "summary.json").read_text())["error"]


def test_existing_results_are_never_overwritten(task, tmp_path):
    (tmp_path / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="empty"):
        runner.run_task(task, tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "keep"


def test_benchmark_keeps_failed_runs_in_denominator(task, tmp_path, monkeypatch):
    def fake_run(task, output, method, seed, model):
        return {
            "task_id": task.task_id,
            "target": task.target.name,
            "method": method,
            "seed": seed,
            "status": "completed" if seed == 1 else "failed",
            "computational_success": seed == 1,
            "docking_evaluations": 2,
            "wall_seconds": 1,
        }

    monkeypatch.setattr(runner, "run_task", fake_run)
    report = runner.benchmark([task], ["fixed"], [1, 2], tmp_path / "benchmark")
    stats = report["aggregates"][0]
    assert stats["runs"] == 2
    assert stats["failed_runs"] == 1
    assert stats["success_rate"] == 0.5
    assert stats["macro_target_success_rate"] == 0.5
    assert stats["total_docking_evaluations"] == 4


def test_interactive_end_of_input_does_not_submit_baseline(task, tmp_path, monkeypatch, fake_dock):
    import io
    import sys

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"tool":"get_task_state","arguments":{}}\n'))
    result = runner.run_task(task, tmp_path / "interactive", method="interactive")
    assert result["status"] == "failed"
    assert result["best_observed_candidate_id"] == "c0000"
    assert result["selected_candidate_id"] is None


@pytest.fixture
def paired_run(task, tmp_path, monkeypatch, fake_dock):
    from ligand_opt import experimental
    from ligand_opt.data import read_csv

    monkeypatch.setattr(runner, "enumerate_edits", lambda smiles, seed: [proposal()])
    runner.run_task(task, tmp_path / "run")
    experimental.prepare(tmp_path, tmp_path / "plan", "fixture", "Ki", 2, 2)
    rows = read_csv(tmp_path / "plan/measurements.csv")
    for i, row in enumerate(rows):
        row.update(sample_id=str(i), value_nM="10" if i % 2 else "20", qc="pass")
    (tmp_path / "raw").write_text("Synthetic test record")
    return rows


def review_fixture(folder, rows):
    from ligand_opt import experimental
    from ligand_opt.data import write_csv

    write_csv(folder / "results.csv", rows, experimental.FIELDS)
    return experimental.review(folder / "plan", folder / "results.csv", folder / "raw",
                               folder / "report")


@pytest.mark.parametrize("value,parent", [("10", "c0001"), ("11", "c0000")])
def test_paired_followup(paired_run, tmp_path, value, parent):
    from ligand_opt.models import load_task

    summary = tmp_path / "run/summary.json"
    original = summary.read_bytes()
    paired_run[-1]["value_nM"] = value
    report = review_fixture(tmp_path, paired_run[::-1])
    assert report["next_parent"] == parent
    followup = load_task(tmp_path / "report/next_task.yaml")
    assert followup.initial_ligand.smiles == report["plan"]["compounds"][parent]
    assert summary.read_bytes() == original
    assert runner.run_task(followup, tmp_path / "next")["status"] == "completed"


def test_qc_blocks_followup(paired_run, tmp_path):
    paired_run[0].update(qc="fail", value_nM="")
    assert review_fixture(tmp_path, paired_run)["status"] == "inconclusive"
    assert not (tmp_path / "report/next_task.yaml").exists()


@pytest.mark.parametrize("key,value", [
    ("target", "other"), ("candidate_id", "c0001"), ("smiles", "C"), ("endpoint", "Kd"),
    ("sample_id", "1"), ("value_nM", "NaN"), ("value_nM", "0"), ("value_nM", ">1"),
    ("plan_sha256", "different"), ("qc", "")])
def test_reject_invalid_feedback(paired_run, tmp_path, key, value):
    paired_run[0][key] = value
    with pytest.raises(ValueError):
        review_fixture(tmp_path, paired_run)
    assert not (tmp_path / "report").exists()


def test_reject_incomplete_or_changed_run(paired_run, tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        review_fixture(tmp_path, paired_run[:-1])
    with (tmp_path / "run/summary.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="changed"):
        review_fixture(tmp_path, paired_run)
