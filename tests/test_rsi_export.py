"""Portable delivery checks must fail closed on edits to the underlying evidence."""

import io
import json
import zipfile
from pathlib import Path

import pytest


@pytest.fixture
def export(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_rsi_export

    return verify_rsi_export


def test_paired_statistics_keep_targets_equal_and_failure_in_denominator(export):
    from ligand_opt.rsi_results import paired

    a = [
        dict(target="rare", task_id=1, dataset="d", passed=True, selected_smiles="C"),
        dict(target="frequent", task_id=2, dataset="d", passed=False),
        dict(target="frequent", task_id=3, dataset="d", passed=False),
    ]
    b = [dict(a[0], passed=False, selected_smiles="CC"), dict(a[1], passed=True), a[2]]
    x = export.pair_counts(a, b)
    assert x["difference"] == 0.25 and x["neither"] == 1 and x["changed"] == 1
    assert x == {k: v for k, v in paired(a, b).items() if k not in {"lower", "upper"}}
    with pytest.raises(ValueError, match="mispaired"):
        export.pair_counts(a, list(reversed(b)))
    with pytest.raises(ValueError, match="repeated"):
        export.pair_counts(a + a, b + b)
    with pytest.raises(ValueError, match="pass field"):
        export.pair_counts(a, [dict(b[0], passed="False"), *b[1:]])


def test_sdk_replay_binds_original_calls_and_model_turns(export, tmp_path):
    for key, raw in (
        ("tool_calls.jsonl", b'{"tool":"submit_candidate"}\n'),
        ("model_turns.jsonl", b"{}\n"),
        ("summary.json", b'{"selected_candidate_id":"c0001"}'),
    ):
        (tmp_path / key).write_bytes(raw)
    calls = export.sha((tmp_path / "tool_calls.jsonl").read_bytes())
    turns = export.sha((tmp_path / "model_turns.jsonl").read_bytes())
    proof = dict(
        input_sha256=calls,
        replay_sha256=calls,
        original_turns_sha256=turns,
        tools=1,
        original_turns_checked=1,
        actions=["submit_candidate"],
        api_requests_sent=0,
        new_dockings=0,
        submitted="c0001",
    )
    assert export.check_replay(tmp_path, proof) == 1
    for change in (
        dict(submitted="c0000"),
        dict(api_requests_sent=1),
        dict(replay_sha256=turns),
        dict(actions=[]),
    ):
        with pytest.raises(ValueError, match="recorded SDK"):
            export.check_replay(tmp_path, proof | change)
    (tmp_path / "model_turns.jsonl").write_bytes(b"{}")
    with pytest.raises(ValueError, match="recorded SDK"):
        export.check_replay(tmp_path, proof)


@pytest.mark.parametrize("change", ["seed", "score", "effort", "smiles", "pose"])
def test_worker_receipts_are_bound_to_the_experiment(export, change):
    """An intact receipt is insufficient if it belongs to a different experiment."""
    job = dict(
        seed=2027, smiles="CO", task={"docking": {"exhaustiveness": 4, "scoring_function": "vina"}}
    )
    result = dict(score=-5.1, status="ok", scoring_function="vina")
    request, output = json.dumps(job).encode(), json.dumps(result).encode()
    receipt = dict(
        candidate="c0001",
        stage="s",
        request_sha256=export.sha(request),
        result_sha256=export.sha(output),
        status="ok",
    )
    expected = dict(
        seed=2026,
        vina_seed=2027,
        effort=4,
        smiles="CO",
        score=-5.1,
        pose_sha256=export.sha(b"pose"),
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("receipts/s/c0001.json", json.dumps(receipt))
        for file, blob in [
            ("request.json", request),
            ("docking.json", output),
            ("best.sdf", b"pose"),
            ("input.sdf", b"parent"),
            ("poses.sdf", b"poses"),
        ]:
            z.writestr("s/c0001/" + file, blob)
    with zipfile.ZipFile(buf) as z:
        export.worker_output(z, receipt, expected)
        mutations = dict(
            seed=dict(seed=2025, vina_seed=2026),
            score=dict(score=-4.8),
            effort=dict(effort=2),
            smiles=dict(smiles="CC"),
            pose=dict(pose_sha256=export.sha(b"wrong")),
        )
        with pytest.raises(ValueError, match="worker"):
            export.worker_output(z, receipt, expected | mutations[change])


def test_even_non_scoring_trace_members_are_checked_against_the_seal(export, tmp_path):
    (tmp_path / "tool_calls.csv").write_text("key,index\n")
    files = {"decisions.jsonl": export.sha(b"original")}
    with zipfile.ZipFile(tmp_path / "traces.zip", "w") as z:
        z.writestr("runs/demo/decisions.jsonl", b"altered")
        z.writestr(
            "runs/demo/seal.json",
            json.dumps(dict(row={}, files=files, sha256=export.digest([{}, files]))),
        )
    with pytest.raises(ValueError, match="decisions.jsonl"):
        export.trials(tmp_path)
