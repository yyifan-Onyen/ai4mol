"""Exercise the bounded driver without paying for any model or launching Vina."""

import fcntl
import subprocess
from pathlib import Path

import pytest

from ligand_opt.utils import write_json


@pytest.fixture
def cycle(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_rsi_cycle as driver

    def plan(split):
        return dict(
            waves=3,
            training_runs=166,
            evaluation_runs=630,
            comparison_arms=7,
            api_requests=0,
            split=split.name,
        )

    calls = []
    monkeypatch.setattr(driver, "plan", plan)
    monkeypatch.setattr(driver, "checked_example", lambda path: None)
    monkeypatch.setattr(
        driver, "invoke", lambda script, stage, *args: calls.append((script.name, stage))
    )
    return driver, tmp_path / "run", tmp_path / "split.json", calls


def test_plan_is_read_only_and_accounts_for_examples(cycle, capsys):
    import json

    driver, root, split, calls = cycle
    driver.run(root, split, None, "plan", 2)
    result = json.loads(capsys.readouterr().out)
    assert not root.exists() and not calls
    assert result["full_cycle_max_dockings"] == 830 + 830 + 6930 + 91
    assert result["api_requests"] == 0 and not result["example_checked"]
    assert result["next_stage"] == "train"


def test_plan_reports_busy_lock_and_partial_stages(cycle):
    driver, root, split, calls = cycle
    study, control = root / "study3", root / "control3"
    write_json(study / "policies/v5.json", {})

    def fn():
        return driver.preview(root, split, None, study, control)

    assert fn()["next_stage"] == "train"
    write_json(control / "policy.json", {})
    assert fn()["next_stage"] == "validate"
    with (study / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = fn()
        assert busy["active_locks"] == ["study3/.lock"] and busy["next_stage"] is None
    assert not calls and not (root / "cycle.json").exists()


def test_bad_example_stops_before_committing_or_launching(cycle, monkeypatch):
    driver, root, split, calls = cycle

    def refuse(_):
        raise ValueError("docking assets")

    monkeypatch.setattr(driver, "checked_example", refuse)
    for stage in ("plan", "report"):
        with pytest.raises(ValueError, match="assets"):
            driver.run(root, split, root.parent / "other", stage, 1)
    assert not calls and not (root / "cycle.json").exists()


@pytest.mark.parametrize("stage", ["train", "validate"])
@pytest.mark.parametrize("resume", [False, True])
def test_stage_boundary_never_touches_reserved_data(cycle, stage, resume):
    driver, root, split, calls = cycle
    if resume:
        for filename in [
            "study3/policies/v5.json",
            "control3/policy.json",
            "study3/selection.json",
        ]:
            write_json(root / filename, {})
    driver.run(root, split, None, stage, 2, suffix="3")
    expected = []
    if not resume or stage == "train":
        expected += [("run_rsi_study.py", "train"), ("compare_rsi_collection.py", "train")]
    if stage == "validate":
        expected.append(("run_rsi_study.py", "validate"))
    assert calls == expected
    assert not (root / "study3/reserved").exists()


def test_example_bound_to_exact_records_before_renewed_execution(cycle):
    driver, root, split, calls = cycle
    source = root.parent / "example"
    write_json(
        source / "protocol.json",
        dict(
            method="rsi",
            task=dict(target=dict(pdb_id="1IEP")),
            review_plan=dict(seeds=[2027, 2028, 2029]),
        ),
    )
    write_json(source / "summary.json", dict(status="completed"))
    write_json(source / "review/review.json", dict(proof="original"))
    driver.run(root, split, source, "train", 1)
    calls.clear()
    write_json(source / "review/review.json", dict(proof="changed"))
    with pytest.raises(ValueError, match="Frozen record"):
        driver.run(root, split, source, "report", 1)
    with pytest.raises(ValueError, match="Frozen record"):
        driver.run(root, split.with_name("other"), None, "train", 1)
    with pytest.raises(ValueError, match="Frozen record"):
        driver.run(root, split, None, "train", 1, "2")
    assert not calls


def test_nonzero_exit_stops_before_validation_and_reservation(cycle, monkeypatch):
    driver, root, split, calls = cycle

    def failure(script, stage, *args):
        calls.append(stage)
        raise subprocess.CalledProcessError(2, script.name)

    monkeypatch.setattr(driver, "invoke", failure)
    with pytest.raises(subprocess.CalledProcessError):
        driver.run(root, split, None, "evaluate", 3)
    assert calls == ["train"]
    assert not (root / "release").exists()


def test_running_cycle_blocks_concurrent_caller(cycle):
    driver, root, split, calls = cycle
    root.mkdir()
    with (root / ".cycle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            driver.run(root, split, None, "train", 1)
    assert not calls
    for stage in ("report", "audit"):
        with pytest.raises(ValueError, match="example"):
            driver.run(root, split, None, stage, 2)


def test_local_subprocess_removes_credentials(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_rsi_cycle

    for key in ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.setenv(key, "test-value")

    def check(command, *, env, check):
        assert check
        assert not any(k.startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_")) for k in env)
        assert command[-1] == "train"

    monkeypatch.setattr(subprocess, "run", check)
    run_rsi_cycle.invoke(tmp_path / "driver.py", "train")


def test_incomplete_examples_are_preserved_only_before_commit(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_rsi_abl1 import preserve_incomplete

    root = tmp_path
    (root / "abl1").mkdir()
    folder = root / "experiments/abl1-v5"
    result = root / "abl1/result.json"
    receipt = folder / "worker_calls.json"
    args = root, folder, receipt, result
    write_json(folder / "partial.json", {})
    preserve_incomplete(*args, audit=True)
    assert folder.exists()
    preserve_incomplete(*args, audit=False)
    (backup,) = (root / "abl1/interrupted").iterdir()
    assert (backup / "partial.json").exists() and not folder.exists()
    write_json(result, {})
    write_json(folder / "partial.json", {})
    with pytest.raises(ValueError, match="committed"):
        preserve_incomplete(*args, audit=False)
    write_json(receipt, [])
    preserve_incomplete(*args, audit=False)
    assert folder.exists()
