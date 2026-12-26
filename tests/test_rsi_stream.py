from pathlib import Path

import pytest


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_rsi_stream
    import run_rsi_stream

    return prepare_rsi_stream, run_rsi_stream


def examples(driver):
    return [
        dict(
            target=t,
            wave=w,
            split=r,
            receptor_sha256=t,
            task_id=f"case{i}",
            initial_smiles=i,
            murcko=i,
            cluster=i,
            line=i,
            source_key=i,
        )
        for i, (t, w, r) in enumerate(driver.schedule())
    ]


def test_stream_chronology_and_budget(stream, tmp_path):
    prep, driver = stream
    rows = examples(prep)
    prep.validate(rows)
    assert len(rows) == 108
    for wave in range(2, 5):
        history, probes = driver.history_for(rows, wave)
        assert len(history) == 18 * (wave - 1) and len(probes) == 18
        assert all(x["wave"] < wave and x["split"] == "experience" for x in history)
        assert not {x["target"] for x in history} & {x["target"] for x in probes}
    (tmp_path / "inputs.json").write_text('{"exhaustiveness":4}')
    assert driver.protocol(tmp_path, rows)["budget"] == dict(
        training=90, probes=180, maximum_dockings=2430
    )


@pytest.mark.parametrize(
    "key", ["task_id", "initial_smiles", "target", "murcko", "cluster", "receptor_sha256"]
)
def test_stream_rejects_overlap_and_missing_slots(stream, key):
    prep, driver = stream
    rows = examples(prep)
    history, probes = driver.history_for(rows, 2)
    probes[0][key] = history[0][key]
    with pytest.raises(ValueError):
        prep.validate(rows)
    with pytest.raises(ValueError):
        driver.history_for(rows, 2)
    with pytest.raises(ValueError):
        prep.validate(rows[1:])


def test_stream_pairing_and_denominators(stream, monkeypatch):
    _, driver = stream
    monkeypatch.setattr(driver, "aggregate", lambda rows: dict(tasks=len(rows)))
    rows = [
        dict(task_id=i, target="t", wave=2, passed=p, selected_smiles=str(i))
        for i, p in enumerate([False, True, False])
    ]
    arms = {
        "rolling": rows,
        "fixed": [dict(r, passed=p) for r, p in zip(rows, [True, False, False], strict=True)],
    }
    result = driver.compare_rows(arms)["fixed"]
    assert result["tasks"] == 3
    assert result["rolling_vs_this"] == dict(gained=1, lost=1, same=1, different_submissions=0)
    arms["fixed"].append(rows[0])
    with pytest.raises(ValueError):
        driver.compare_rows(arms)


def test_logical_reuse_references_the_same_execution(stream, tmp_path):
    import json

    import build_rsi_stream_report as report

    row = dict(folder="rolling/probe/v1/T", task_id="T", wave=2)
    paths = {}
    for w in range(1, 5):
        path = tmp_path / f"wave{w}.json"
        item = dict(rolling=[], fixed=[], probe={})
        if w == 2:
            item["probe"] = {arm: [row] for arm in ("fixed", "rolling", "first")}
        path.write_text(json.dumps(item))
        paths[str(w)] = report.sha256(path)
    result = dict(waves=paths, seals={row["folder"]: "stub"})
    labels, observed = report.bind(tmp_path, result)
    assert labels[row["folder"]] == ["fixed", "rolling", "first"] and len(observed) == 1
    source = tmp_path / "wave2.json"
    edited = json.loads(source.read_text())
    edited["probe"]["rolling"][0]["task_id"] = "OTHER"
    source.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="Changed wave"):
        report.bind(tmp_path, result)
    paths["2"] = report.sha256(source)
    with pytest.raises(ValueError, match="Conflicting"):
        report.bind(tmp_path, result)


def test_stream_chronology_controls_on_future_tasks_only(stream):
    import build_rsi_stream_report as report

    records = []
    for arm in report.ARMS:
        for target in ("A", "B"):
            passed = arm == "rolling" and target == "A"
            records.append(
                dict(
                    task_id=target,
                    target=target,
                    wave=3,
                    arm=arm,
                    dataset="dockstring",
                    passed=passed,
                    selected_smiles="CC" if passed else "C",
                    search_delta=1,
                    worst=1 if passed else -1,
                    status="completed",
                    trials=[0.0] * 3,
                    submissions=1,
                    baseline_returned=not passed,
                    search_pass=True,
                    valid_edits=4,
                    proposals=4,
                    search_cost=5,
                    review_cost=6,
                    calls=12,
                    tool_errors=0,
                    cached_evaluations=0,
                    api_requests=0,
                )
            )
    result = report.comparison(records)
    assert result["paired"]["fixed"]["difference"] == 0.5
    assert result["scores"]["fixed"]["rolling_vs_this"]["gained"] == 1
    with pytest.raises(ValueError):
        report.comparison(records[1:])


def test_post_stream_panel_is_fixed_and_excludes_original_targets(stream):
    from run_rsi_holdout import schedule

    source, _ = stream
    earlier = source.TARGETS
    others = {f"new{i}" for i in range(11)}
    all_targets = set(earlier) | others | {"ABL1"}
    panel = schedule(earlier, all_targets)
    assert len(panel) == 33 and set(panel) == others
    assert panel == schedule(earlier[::-1], sorted(all_targets, reverse=True))
    assert panel[:11] == panel[11:22] == panel[22:]
    with pytest.raises(ValueError):
        schedule(earlier, all_targets - {"new3"})
    with pytest.raises(ValueError):
        schedule(earlier[1:], all_targets)


def test_frozen_arm_cannot_reuse_a_different_study(stream, tmp_path):
    import json

    from build_rsi_stream_report import bind

    from ligand_opt.utils import sha256

    _, driver = stream
    signatures = {}
    roles = {}
    for arm in driver.ARMS:
        file = tmp_path / (arm + ".json")
        row = dict(wave=5, folder=arm, policy=arm)
        file.write_text(json.dumps([row]))
        signatures[arm] = sha256(file)
        roles[arm] = [arm]
    result = dict(arms=signatures, seals={arm: "example" for arm in roles})
    recorded, observed = bind(tmp_path, result)
    assert recorded == roles and set(observed) == set(roles)
    p = tmp_path / "first.json"
    p.write_bytes((tmp_path / "cold.json").read_bytes())
    with pytest.raises(ValueError, match="Changed frozen"):
        bind(tmp_path, result)
    signatures["first"] = sha256(p)
    with pytest.raises(ValueError, match="Unaccounted"):
        bind(tmp_path, result)


@pytest.mark.parametrize("effort", [2, 4])
def test_stream_protocol_records_exact_docking_setting(stream, tmp_path, effort):
    import json

    prep, driver = stream
    (tmp_path / "inputs.json").write_text(json.dumps(dict(exhaustiveness=effort)))
    spec = driver.protocol(tmp_path, examples(prep))
    assert spec["exhaustiveness"] == effort and f"exhaustiveness {effort}," in spec["objective"]
    with pytest.raises(ValueError, match="differs"):
        prep.inputs(tmp_path / "missing", tmp_path, audit=True, exhaustiveness=6 - effort)


@pytest.mark.parametrize("value", [None, True, 0, 2.0, "2", 8])
def test_stream_typed_search_effort_must_be_explicit_when_auditing(stream, value):
    with pytest.raises(ValueError, match="exhaustiveness"):
        stream[0].checked_effort(value)


def test_effort_match_ignores_only_the_declared_parameter(stream):
    from audit_rsi_efforts import normalized_task

    def task(e, seed=2026, score="vina"):
        return dict(
            task=dict(id="x", docking=dict(exhaustiveness=e, seed=seed, scoring_function=score))
        )

    assert normalized_task(task(2), 2) == normalized_task(task(4), 4)
    assert normalized_task(task(2), 2) != normalized_task(task(4, 2027), 4)
    assert normalized_task(task(2), 2) != normalized_task(task(4, score="other"), 4)
    with pytest.raises(ValueError, match="effort"):
        normalized_task(task(4), 2)


def test_effort_panel_is_locked_and_excludes_source_clusters(stream):
    from audit_rsi_efforts import ensure_disjoint

    def cohort(k):
        return {
            "engine": "same",
            "lock": "frozen",
            "inputs": {
                k: {
                    a: k
                    for a in (
                        "target",
                        "receptor_sha256",
                        "initial_smiles",
                        "task_id",
                        "cluster",
                        "murcko",
                        "source_key",
                        "line",
                    )
                }
            },
        }

    original, extra = cohort("first"), cohort("panel")
    ensure_disjoint(original, extra)
    with pytest.raises(ValueError, match="lock"):
        ensure_disjoint(original, dict(extra, lock="updated"))
    extra["inputs"]["panel"]["cluster"] = "first"
    with pytest.raises(ValueError, match="cluster"):
        ensure_disjoint(original, extra)


def test_effort_replay_denominators_and_pair_direction(stream):
    from audit_rsi_efforts import ARMS, matched_outputs

    sets = {}
    for e in (2, 4):
        for panel in (False, True):
            rows = {}
            for n in range(33 if panel else 54):
                wave = 5 if panel else 2 + n // 18
                for arm in ARMS:
                    rows[arm, n] = dict(
                        target=f"t{n // 3}",
                        task_id=n,
                        wave=wave,
                        dataset="dockstring",
                        initial_smiles=str(n),
                        selected_smiles=arm,
                        passed=e == 4 and arm == "rolling" and n % 3 == 2,
                    )
            sets[e, panel] = dict(engine="same", inputs={}, signatures={}, rows=rows)
    tab, targets, comparisons = matched_outputs(sets)
    assert len(tab) == 348 and len(targets) == 58
    assert comparisons["primary"]["efforts"]["4"]["passes"]["rolling"] == 12
    assert comparisons["primary"]["high_vs_low"]["rolling"]["wins"] == 12
    assert comparisons["holdout"]["efforts"]["2"]["rolling_vs_fixed"]["losses"] == 0
    sets[4, True]["signatures"] = {"broken": "changed"}
    with pytest.raises(ValueError, match="mismatch"):
        matched_outputs(sets)


def test_selection_change_distinguishes_rank_from_candidate_availability(stream):
    from audit_rsi_paths import compare

    a = dict(parent="p", first={"a", "b"}, pool=set("pabcd"), selected="a", passed=False)
    b = dict(a, selected="b", passed=True)
    both = compare(a, b, True)
    assert both["different_but_both_available"] and not both["missing_in_other_pool"]
    c = dict(b, first={"c", "d"}, pool=set("pcdef"), selected="e")
    separate = compare(a, c, True)
    assert separate["missing_in_other_pool"] and not separate["different_but_both_available"]
    assert separate["shared_first"] == 0 and separate["shared_children"] == 2
    same = compare(dict(a, selected="p"), dict(c, selected="p", passed=False), True)
    assert same["same_submission"] and not same["missing_in_other_pool"]
    with pytest.raises(ValueError, match="same submission"):
        compare(a, dict(a, passed=True), True)
    assert compare(a, dict(a, passed=True), False)["outcome_flipped"]


def test_candidate_acquisition_rejects_incomplete_or_premature_commit(stream):
    from audit_rsi_paths import reconstruct

    first = dict(
        tool="get_task_state",
        arguments={},
        result=dict(initial=dict(candidate_id="c0000", smiles="CCC", status="ok")),
    )
    commit = dict(tool="submit_candidate", arguments={"candidate_id": "c0000"}, result={})
    with pytest.raises(ValueError, match="premature"):
        reconstruct([first, commit, commit], {})
    with pytest.raises(ValueError, match="incomplete acquisition"):
        reconstruct([first, commit], {})
    with pytest.raises(ValueError, match="evaluation identity"):
        reconstruct(
            [
                first,
                dict(tool="evaluate_candidate", arguments={"candidate_id": "c0001"}, result={}),
                commit,
            ],
            {},
        )
