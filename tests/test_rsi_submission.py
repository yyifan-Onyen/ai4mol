"""A review measurement may score an earlier choice but cannot be used to make it."""

from pathlib import Path

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_rsi_submission as driver

    return driver


def sample(a, b, c):
    return dict(smiles="C", primary=a, extra1=b, extra2=c)


def test_frozen_methods_reject_unplanned_features(driver):
    items = {"top": sample(2, 0.01, 3), "robust": sample(1, 1, 1)}
    assert driver.choose(items, "top") == dict(
        submitted="top", paired="robust", median="top", minimum="robust"
    )
    assert not any(driver.choose({}, "c0000").values())
    with pytest.raises(ValueError):
        driver.choose(items, "c0000")
    items["top"]["seed_2028"] = 1
    with pytest.raises(ValueError):
        driver.choose(items, "top")


def test_missing_costly_measurements_stay_missing(driver):
    items = {"top": sample(2, 3, None), "robust": sample(1, 1, 1)}
    assert driver.choose(items, "top") == dict(
        submitted="top", paired="top", median="robust", minimum="robust"
    )
    with pytest.raises(ValueError):
        driver.lock_case((None, {"split": "reserved"}, None))


def simulate(driver, challenger_wins):
    items = {"top": sample(2, -1, -1), "next": sample(1, 1, 1)}
    cases, outcomes = [], []
    for n, win in enumerate(challenger_wins, 1):
        key = f"t{n}"
        cases.append(
            dict(
                task_id=key,
                target=key,
                wave=n,
                candidates=items,
                choices=driver.choose(items, "top"),
                threshold=0.5,
            )
        )
        for seed in driver.CHECKS:
            records = {
                "c0000": -8.0,
                "top": -8.499999 if win else -8.5,
                "next": -8.5 if win else -8.4,
            }
            for cid, score in records.items():
                outcomes.append(dict(task_id=key, seed=seed, cid=cid, score=score))
    return cases, outcomes


def test_prior_waves_only_and_no_rounding_at_gate(driver):
    cases, workers = simulate(driver, [True, False, False])
    summary, rows, candidates = driver.decisions(cases, workers)
    assert [r["rule"] for r in rows] == ["submitted", "paired", "paired"]
    assert [h["prior_tasks"] for h in summary["history"]] == [0, 1, 2]
    assert summary["totals"]["rolling"] == 0
    assert summary["totals"]["ceiling"] == 3
    assert summary["totals"]["submitted"] == 2
    assert not candidates[0]["passed"] and candidates[1]["passed"]
    assert summary["totals"]["extra_dockings"] == dict(submitted=0, paired=9, median=18, minimum=18)
    _, changed, _ = driver.decisions(*simulate(driver, [True, True, True]))
    assert [c["rule"] for c in changed[:2]] == [r["rule"] for r in rows[:2]]


def test_missing_trial_and_zero_opportunity_are_counted(driver):
    cases, workers = simulate(driver, [True])
    workers[-1]["score"] = None
    cases.append(
        dict(
            task_id="b",
            target="c",
            wave=2,
            candidates={},
            choices=driver.choose({}, "c0000"),
            threshold=0.5,
        )
    )
    result, _, _ = driver.decisions(cases, workers)
    assert result["totals"]["tasks"] == 2
    assert result["totals"]["no_eligible"] == 1
    assert result["totals"]["unknown"] == 1
    assert result["totals"]["ceiling"] == 0
    with pytest.raises(KeyError):
        driver.decisions(cases, workers[:-1])
