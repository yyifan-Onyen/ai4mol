"""A fixed, paired post-selection check for single-input designs."""

from __future__ import annotations

from pathlib import Path

from .utils import sha256, write_json

PAIRED = "three-paired-seeds-v1"


def plan(seed: int, effort: int) -> dict:
    return dict(
        rule=PAIRED, seeds=[seed + i for i in range(1, 4)], exhaustiveness=effort, max_dockings=6
    )


def verify_pairs(run: Path, frozen: dict, *, dock_fn=None) -> int:
    """Repeat the locked pair. Never discard failed repeats or select another proposal."""
    from .reassessment import finished_run
    from .workflow_replay import verify_submission

    task, protocol, _ = finished_run(run)
    if (
        frozen != plan(protocol["seed"], task.docking.exhaustiveness)
        or frozen != protocol["review_plan"]
    ):
        raise ValueError("Review plan differs from the original protocol")
    path = run / "review"
    path.mkdir(exist_ok=False)
    record = dict(
        rule=PAIRED,
        protocol_sha256=sha256(run / "protocol.json"),
        summary_sha256=sha256(run / "summary.json"),
        trials=[],
        status="running",
    )
    write_json(path / "review.json", record)
    count = 0
    for index, seed in enumerate(frozen["seeds"], 1):
        trial = path / f"trial_{index}"
        try:
            row = verify_submission(run, seed, frozen["exhaustiveness"], output=trial, dock_fn=dock_fn)
        except Exception:
            record["status"] = "failed"
            write_json(path / "review.json", record)
            raise
        count += row["docking_calls"]
        record["trials"].append(sha256(trial / "review.json"))
        write_json(path / "review.json", record)
    record.update(status="completed", docking_calls=count)
    write_json(path / "review.json", record)
    return count
