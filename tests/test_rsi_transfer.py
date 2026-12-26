from pathlib import Path

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_rsi_transfer

    return audit_rsi_transfer


def test_never_use_later_targets_or_promote_with_a_single_vote(driver, monkeypatch):
    actions = [dict(operation="attach", atom_index=i, fragment_smiles="[*]C") for i in (3, 6)]

    def rank(parent, prior, options, count, policy, seed, explore):
        assert count == 1 and seed == 2026 and len(options) == 2 and not explore
        return [actions[policy]]

    monkeypatch.setattr(driver, "rank", rank)
    policies = dict(cold=0, single=1, median=0, minimum=1)
    assert driver.order(actions, [], {}, policies, 2026)["consensus"] == 0
    policies["median"] = 1
    assert driver.order(actions, [], {}, policies, 2026)["consensus"] == 1
    policies["cold"] = 1
    with pytest.raises(ValueError, match="reproduced"):
        driver.order(actions, [], {}, policies, 2026)
    with pytest.raises(ValueError, match="different"):
        driver.order([actions[0], actions[0]], [], {}, policies, 2026)
    with pytest.raises(ValueError, match="subsequent"):
        driver.fixed_opportunities((None, dict(split="reserved", wave=0), None, None, None))
    entries = [
        dict(task_id="a", target="T", wave=1, split="experience"),
        dict(task_id="b", target="T", wave=2, split="experience"),
    ]
    with pytest.raises(ValueError, match="Learning target"):
        driver.policies_for_wave(2, entries, None, "", [], {})
    entries[1].update(target="V", split="validation")
    with pytest.raises(ValueError, match="experience"):
        driver.policies_for_wave(2, entries, None, "", [], {})


def test_contrasts_are_relative_to_logged_parent_and_keep_missing(driver):
    choices = dict.fromkeys(driver.ARMS, 1)
    choices["cold"] = 0
    table = [
        dict(
            task_id="a",
            target="T",
            wave=2,
            batches=[dict(batch=2, parent="c0002", children=["c0003", "c0004"], choices=choices)],
        )
    ]
    scores = []
    for seed in (2026, *driver.CALIBRATION_SEEDS):
        for cid, score in enumerate([-5, -6, -8, -8.75, -9.0 if seed != 9127 else -7.9]):
            scores.append(dict(task_id="a", seed=seed, cid=f"c{cid:04d}", score=score))
    rows = driver.compare(table, scores)
    assert rows[0]["gain0"] == 0.75 and rows[0]["gain1"] == pytest.approx(-0.1)
    assert driver.metrics(rows)["arms"]["median"]["losses"] == 1
    scores[-1]["score"] = None
    result = driver.metrics(driver.compare(table, scores))
    assert result == dict(pairs=1, missing=1, targets=0, arms={})


def test_target_balance_and_margin_are_separate(driver):
    choices = dict.fromkeys(driver.ARMS, 1)
    choices["cold"] = 0
    rows = [
        dict(status="ok", target=t, gain0=0, gain1=g, **choices)
        for t, g in [("A", 0.5), ("A", 0.5), ("A", 0.5), ("B", -0.5)]
    ]
    record = driver.metrics(rows)["arms"]["median"]
    assert record["mean_gain"] == 0.25 and record["macro_change"] == 0
    assert record["above_margin"] == 3 and record["changed"] == 4
