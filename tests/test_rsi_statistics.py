import pytest

from ligand_opt.rsi_results import paired, selection_history


def observations(*values):
    return [
        dict(dataset="primary", target=t, task_id=f"{t}-{i}", passed=bool(flag))
        for i, (t, flag) in enumerate(values)
    ]


def test_paired_effect_uses_equal_targets_and_keeps_zero_cells():
    baseline = observations(("large", 0), ("large", 1), ("large", 0), ("small", 1))
    new = observations(("large", 1), ("large", 1), ("large", 0), ("small", 0))
    result = paired(new, baseline[::-1])
    assert result["wins"] == result["losses"] == result["both"] == result["neither"] == 1
    assert result["difference"] == pytest.approx(-1 / 3)
    assert result["lower"] == -1 and result["upper"] == pytest.approx(1 / 3)
    assert paired(new[::-1], baseline) == result
    assert paired(new, new)["difference"] == paired(new, new)["upper"] == 0
    with pytest.raises(ValueError, match="Repeated"):
        paired([*new, new[0]], baseline)
    with pytest.raises(ValueError, match="same tasks"):
        paired(new[:-1], baseline)


def test_selection_is_recomputed_before_reporting():
    base = dict(
        tasks=5,
        targets=2,
        passed=1,
        macro_pass=0.2,
        macro_worst=-1.0,
        failed=0,
        cached_evaluations=0,
        tool_errors=0,
        api_requests=0,
    )
    result = {"v0": base, "v1": dict(base, passed=2, macro_pass=0.4, macro_worst=-2)}
    saved = dict(selected=0, history=[dict(incumbent=0, challenger=1, advance=False)])
    (row,) = selection_history(result, saved, [0, 1])
    assert not row["advance"] and not row["stable"] and row["more"] and row["macro"]
    with pytest.raises(ValueError, match="decision"):
        selection_history(result, dict(saved, selected=1), [0, 1])
