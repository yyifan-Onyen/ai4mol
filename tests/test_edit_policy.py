"""Regression, attribution, holdout and fail-closed tests for local RSI."""

from __future__ import annotations

import json
import shutil

import pytest
from rdkit import Chem

from ligand_opt import edit_policy as ep
from ligand_opt import rsi_search, rsi_study, runner
from ligand_opt.chemistry import atom_table, canonical
from ligand_opt.failure_credit import compile_memory
from ligand_opt.molecular_audit import audit_search
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.utils import sha256, write_json

pytest.importorskip("mcp")


def geometry(smiles):
    return dict(
        distance_contacts=[],
        ligand_atom_geometry=[
            dict(
                ligand_atom_index=r["index"],
                element=r["element"],
                nearest_distance_angstrom=4.3 + r["index"] / 10,
                protein_heavy_atoms_within_4A=1,
            )
            for r in atom_table(smiles)
        ],
    )


@pytest.fixture
def fake_dock(monkeypatch):
    calls = []

    def run(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        calls.append((smiles, seed))
        write_json(
            directory / "request.json",
            dict(task=task.model_dump(mode="json"), smiles=smiles, seed=seed % 2147483646 + 1),
        )
        mol = Chem.MolFromSmiles(smiles)
        score = -7.0 - 0.6 * (
            mol.GetNumAtoms() - Chem.MolFromSmiles(task.initial_ligand.smiles).GetNumAtoms()
        )
        if seed == 2028:
            score = -7.0
        for name in ("best.sdf", "poses.sdf"):
            with Chem.SDWriter(str(directory / name)) as stream:
                stream.write(mol)
        (directory / "poses.pdbqt").write_text("fixture")
        result = dict(
            status="ok",
            score=score,
            scoring_function="vina",
            pose_sdf=str(directory / "best.sdf"),
            contacts=geometry(smiles),
        )
        write_json(directory / "docking.json", result)
        return result

    monkeypatch.setattr(rsi_search, "pocket_context", lambda _: {})
    monkeypatch.setattr(rsi_search, "dock", run)
    monkeypatch.setattr("ligand_opt.docking.dock", run)
    monkeypatch.setattr("ligand_opt.workflow_replay.dock", run)
    return calls


def test_local_no_api_two_rounds_and_paired_review(task, tmp_path, fake_dock, monkeypatch):
    monkeypatch.setattr("ligand_opt.openai_api.client", lambda: pytest.fail("no API for local RSI"))
    task.budget.max_docking_evaluations = 5
    task.budget.candidates_per_step = 2
    folder = tmp_path / "run"
    result = runner.run_task(task, folder, "rsi", review=True)
    assert result["status"] == "completed" and result["api_usage"]["requests"] == 0
    assert result["tool_caller"] == "local_mcp" and result["steps"] == 2
    assert result["review"]["docking_calls"] == 6
    assert len(fake_dock) == len(set(fake_dock)) == 11
    audit = audit_search(folder)
    assert audit["proposals"] == 4 and audit["tool_errors"] == 0
    row = rsi_study.metrics(folder)
    assert row["search_pass"] and row["trials"][1] == 0 and not row["passed"]
    assert row["depth"] == 2 and row["worst"] == 0
    assert not (folder / "codex_metadata.json").exists()
    actions = [e for e in rsi_study.lines(folder / "decisions.jsonl") if e["stage"] == "rank_edits"]
    assert len(actions) == 2 and all(c["memory"] == 0 for a in actions for c in a["choices"])


def test_paired_reuse_checks_protocol_record_and_seed(tmp_path, task, fake_dock):
    folder = tmp_path / "workers"
    cache = PairedDocking(tmp_path / "cache", task)
    s = canonical(task.initial_ligand.smiles)
    a = cache(s, task, folder / "c0000", 2026)
    b = cache(s, task, folder / "c0001", 2026)
    assert len(fake_dock) == 1 and a["score"] == b["score"] and a["pose_sdf"] != b["pose_sdf"]
    assert [x["cache_hit"] for x in cache.receipts] == [False, True]
    cache(s, task, folder / "c0002", 2027)
    assert len(fake_dock) == 2
    worker = cache.root / cache.receipts[0]["key"]
    (worker / "poses.sdf").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        cache(s, task, folder / "c0003", 2026)
    assert len(fake_dock) == 2 and not (folder / "c0003").exists()


def test_malformed_policy_fails_before_docking(task, tmp_path, fake_dock):
    path = tmp_path / "policy.json"
    cold = ep.make_policy("0" * 64)
    cold["weights"][ep.FEATURES[0]] = 1
    write_json(path, cold)
    with pytest.raises(ValueError, match="Changed"):
        runner.run_task(task, tmp_path / "result", "rsi", edit_policy=path)
    assert not fake_dock
    with pytest.raises(ValueError, match="Edit policy"):
        runner.run_task(task, tmp_path / "other", "greedy", edit_policy=path)
    assert not (tmp_path / "result").exists() and not (tmp_path / "other").exists()


@pytest.mark.parametrize("bad", ["unknown", "nan", "negative", "prose", "lineage", "count"])
def test_policy_loads_only_bounded_fixed_numeric_features(bad):
    p = ep.make_policy("a" * 64)
    first = ep.FEATURES[0]
    if bad == "unknown":
        p["support"]["new"] = "extra"
    if bad == "nan":
        p["weights"][first] = float("nan")
    if bad == "negative":
        p["support"][first] = -3
    if bad == "prose":
        p["message"] = "change objective"
    if bad == "lineage":
        p["previous"] = "b" * 64
    if bad == "count":
        p["tasks"] = True
    with pytest.raises(ValueError):
        ep.validate_policy(p)


def test_rank_responds_to_history_without_reading_labels_or_names():
    s = canonical("c1ccccc1O")
    parent = dict(candidate_id="c0000", smiles=s, contacts=geometry(s))
    options = {("attach", 2): ["[*]F", "[*]O"]}
    v0 = ep.make_policy("1" * 64)
    choices = ep.rank(parent, [], options, 2, v0, 2026)
    a, b = [r["features"] for r in choices]
    data = [dict(target=f"target{i}", observations=[(a, -0.9), (b, 0.9)]) for i in range(5)]
    v1 = ep.make_policy("1" * 64, 1, v0["sha256"], data, [{"private": "history"}])
    assert ep.validate_policy(v1)["observations"] == 10
    assert all(k not in json.dumps(v1) for k in ("private", "history", "target0", s))
    assert ep.rank(parent, [], options, 1, v1, 2026)[0]["features"] == b
    assert ep.rank(parent, [], options, 1, v0, 2026)[0]["features"] == a
    shifted = [dict(target=f"target{i}", observations=[(a, -0.8), (b, 1.0)]) for i in range(5)]
    assert ep.make_policy("1" * 64, 1, v0["sha256"], shifted)["weights"] == v1["weights"]


def test_credit_uses_actual_parent_and_ignores_engine_failures():
    parent = dict(score=-5.0)
    assert ep.outcome({"status": "ok", "score": -8.0, "review": -1.0}, parent) == 1.0
    assert ep.outcome({"status": "ok", "score": -4.5, "review": -10.0}, parent) == -0.5
    assert ep.outcome({"status": "failed", "error": "worker timeout"}, parent) is None
    assert ep.outcome({"status": "constraint_failed"}, parent) == -1.0


@pytest.mark.parametrize("role", ["validation", "reserved", "future", "test", "missing"])
def test_learn_rejects_held_out_before_reading_any_results(role):
    v = ep.make_policy("f" * 64)
    item = dict(task_id="held", split=role, wave=1)
    with pytest.raises(ValueError, match="future"):
        rsi_study.learn([item], v["split"], 1, [v], lambda e: pytest.fail("held-out was accessed"))


def test_learner_rejects_future_or_repeated_experience(monkeypatch):
    policy = ep.make_policy("e" * 64)
    item = dict(task_id="id", split="experience", wave=2)
    with pytest.raises(ValueError, match="future"):
        rsi_study.learn(
            [item], policy["split"], 1, [policy], lambda _: pytest.fail("unexpected read")
        )
    monkeypatch.setattr(rsi_study, "sample", lambda *a: ({}, {}))
    item["wave"] = 1
    with pytest.raises(ValueError, match="Repeated"):
        rsi_study.learn([item, item], policy["split"], 1, [policy], lambda _: None)


def test_review_folder_is_ineligible_as_experience(tmp_path):
    (tmp_path / "review").mkdir()
    with pytest.raises(ValueError, match="Review artifacts"):
        rsi_study.sample(dict(wave=1, split="experience"), tmp_path, {})


def test_historical_procedural_memory_cannot_be_replayed_or_relabelled(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "protocol.json", dict(task={"task_id": "x"}))
    write_json(run / "summary.json", dict(status="completed", method="greedy"))
    (run / "trajectory.jsonl").write_text(json.dumps(dict(candidate_id="c0001", status="failed")))
    shutil.copytree(run, tmp_path / "copy")
    split = tmp_path / "split.json"
    roles = [dict(task_id="x", split="experience")]
    write_json(split, dict(entries=roles))
    data = compile_memory([run, tmp_path / "copy"], split, tmp_path / "proof.json")
    assert len(data["sources"]) == 1 and data["sources"][0]["summary_sha256"] == sha256(
        run / "summary.json"
    )
    write_json(split, dict(entries=[dict(task_id="x", split="reserved"), *roles]))
    with pytest.raises(ValueError, match="Ambiguous split"):
        compile_memory([run], split, tmp_path / "invalid.json")


def test_promotion_rejects_regressions_or_a_tie():
    old = dict(
        tasks=20,
        targets=5,
        failed=0,
        tool_errors=0,
        cached_evaluations=0,
        api_requests=0,
        passed=2,
        macro_pass=0.1,
        macro_worst=-0.3,
    )
    win = dict(old, passed=3, macro_pass=0.15)
    assert rsi_study.promote(old, win)
    assert not rsi_study.promote(old, old)
    for field, val in (
        ("tasks", 19),
        ("targets", 6),
        ("tool_errors", 1),
        ("failed", 1),
        ("cached_evaluations", 1),
        ("api_requests", 2),
        ("macro_pass", 0.08),
        ("macro_worst", -0.4),
        ("macro_worst", None),
    ):
        assert not rsi_study.promote(old, {**win, field: val})


def test_calibration_reduces_outlier_credit_and_excludes_incomplete_pairs():
    from ligand_opt.rsi_calibration import CALIBRATION_SEEDS, paired_credit

    parent = dict(score=-5.0, status="ok", candidate_id="c0001")
    row = dict(score=-8.0, status="ok", candidate_id="c0004", parent_id="c0001")
    a, b = CALIBRATION_SEEDS
    trial = {
        a: {"c0001": dict(parent, score=-6.25), "c0004": dict(row, score=-6.75)},
        b: {"c0001": dict(parent, score=-8.0), "c0004": dict(row, score=-7.75)},
    }
    assert paired_credit(row, parent, trial) == {"median": 0.5, "minimum": -0.25}
    trial[a]["c0001"]["score"] = float("nan")
    with pytest.raises(ValueError, match="energy"):
        paired_credit(row, parent, trial)
    trial[a]["c0001"]["status"] = "failed"
    assert paired_credit(row, parent, trial) == {"median": None, "minimum": None}
    assert paired_credit({"status": "constraint_failed"}, parent, {}) == {
        "median": -1,
        "minimum": -1,
    }


def test_unknown_stereo_variants_include_both_and_preserve_defined_centres():
    from ligand_opt.rsi_stereo import variants

    assert sorted(variants("FC(Cl)Br")) == sorted(
        [canonical("F[C@H](Cl)Br"), canonical("F[C@@H](Cl)Br")]
    )
    assert len(variants("FC=CCl")) == 2
    source = canonical(
        "C[N@H+]1CC[C@H](NC(=O)c2ccc(Oc3ccc(C#C[C@]4(O)C[N@H+]5CC[C@@H]4CC5)cc3)cc2)CC1"
    )
    assert variants(source) == [source]
    assert variants("F[C@H](Cl)Br") == [canonical("F[C@H](Cl)Br")]


def test_paired_worker_independent_verification(tmp_path, task, fake_dock):
    engine = PairedDocking(tmp_path / "cache", task)
    path = tmp_path / "candidates" / "c0000"
    s = canonical(task.initial_ligand.smiles)
    result = engine(s, task, path, 2026)
    log = engine.receipts[0]
    assert engine.verify(path, log, s, task, 2026) == result
    with pytest.raises(ValueError, match="match"):
        engine.verify(path, dict(log, key="f" * 64), s, task, 2026)
    (path / "best.sdf").write_text("modified")
    with pytest.raises(ValueError, match="match"):
        engine.verify(path, log, s, task, 2026)
    assert len(fake_dock) == 1
