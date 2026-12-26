"""The expanded shortlist is an independent audit. Its decision never sees confirmation data."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture()
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("audit_rsi_pool")


def test_pool_ranks_only_two_seed_survivors(audit):
    scores = {
        "primary": {"a": 4.7, "b": 1.1, "c": 1.7, "d": 0.49999999, "e": 1.9},
        "second": {"a": 0.1, "b": 0.7, "c": 0.6, "d": 1.9, "e": 1.2},
        "stability1": {"b": 0.5, "c": 0.8, "d": 1.8, "e": 0.9},
        "stability2": {"b": 0.9, "c": 1.4, "d": 1.9, "e": None},
    }
    chosen, lower = audit.choose(scores, 0.5)
    assert chosen == "c" and lower == {"b": 0.5, "c": 0.6}
    for name in audit.REVIEW:
        with pytest.raises(ValueError, match="prespecified"):
            audit.choose(dict(scores, **{name: {"b": 5}}), 0.5)


def test_pool_is_deterministic_and_can_retain_baseline(audit):
    scores = {name: {"z": 0.5, "a": 0.5} for name in audit.SEARCH}
    assert audit.choose(scores, 0.5) == ("a", {"a": 0.5, "z": 0.5})
    scores["second"] = {"z": None, "a": 0}
    assert audit.choose(scores, 0.5) == ("c0000", {})
    assert {s for s, _ in audit.SEARCH.values()}.isdisjoint(s for s, _ in audit.REVIEW.values())
    assert len(set(audit.REVIEW.values())) == len(audit.REVIEW)


def test_pool_rejects_a_held_out_register(audit, tmp_path):
    import check_rsi_repairs

    with pytest.raises(ValueError, match="reserved"):
        check_rsi_repairs.repair([], tmp_path / "none", "reserved")
    assert not (tmp_path / "none").exists()
