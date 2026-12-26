"""Run one bounded, resumable, local RSI experiment. This command never calls a model."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_rsi_abl1 import checked_example
from run_rsi_study import freeze

from ligand_opt.edit_policy import load_policy
from ligand_opt.rsi_stereo import variants
from ligand_opt.rsi_study import check_split, read
from ligand_opt.utils import sha256, source_sha256

SCRIPTS = Path(__file__).resolve().parent
STAGES = ("plan", "train", "validate", "evaluate", "report", "audit")


def plan(split):
    data = check_split(split)
    entries = data["entries"]
    waves = max(e["wave"] for e in entries)
    if data["seed"] != 2026 or not 2 <= waves <= 18:
        raise ValueError("Expected 2–18 complete waves and search seed 2026")
    if any(variants(e["initial_smiles"]) != [e["initial_smiles"]] for e in entries):
        raise ValueError("Resolve all inputs with resolve_rsi_stereo.py before training")
    if any(
        not any(e["split"] == role and e["dataset"] == dataset for e in entries)
        for role, dataset in (
            ("validation", "molgenbench"),
            ("reserved", "molgenbench"),
            ("reserved", "dockstring"),
        )
    ):
        raise ValueError("Expected validation, primary holdout and stress cohorts")
    count = sum(e["split"] == "experience" for e in entries)
    evaluation = len(entries) - count
    return dict(
        format="ligopt-local-cycle-1",
        split_sha256=sha256(split),
        engine=source_sha256(),
        drivers={
            name: sha256(SCRIPTS / name)
            for name in (
                "run_rsi_study.py",
                "compare_rsi_collection.py",
                "compare_rsi_abl1.py",
                "check_rsi_decisions.py",
            )
        },
        waves=waves,
        training_runs=2 * count,
        evaluation_runs=(waves + 4) * evaluation,
        comparison_arms=waves + 4,
        api_requests=0,
    )


def example_inputs(source):
    checked_example(source)
    return {p: sha256(source / p) for p in ("protocol.json", "summary.json", "review/review.json")}


def preview(root, split, source, study, control):
    """Read only. Stage markers are progress hints, never a substitute for an audit."""
    current = dict(plan(split), study=study.name)
    if (root / "cycle.json").exists():
        freeze(root / "cycle.json", current, audit=True)
    if source is not None:
        example = example_inputs(source)
        if (root / "example.json").exists():
            freeze(root / "example.json", example, audit=True)
    active = []
    for path in [root / ".cycle.lock", study / ".lock", control / ".lock", root / "abl1/.lock"]:
        if path.is_file():
            with path.open("r") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    active.append(str(path.relative_to(root)))
    markers = {
        "train": [
            study / f"policies/v{current['waves'] + 2}.json",
            control / "policy.json",
        ],
        "validate": [study / "selection.json"],
        "evaluate": [study / "reserved.json", control / "reserved.json"],
        "report": [root / "release/manifest.json"],
    }
    present = [k for k, paths in markers.items() if all(p.is_file() for p in paths)]
    pending = next((k for k in markers if k not in present), "audit")
    # Both collectors use at most five workers per task. Only rolling experience
    # gets two further calibration seeds. The ABL1 example adds a high-effort pair.
    costs = dict(
        training=current["training_runs"] * 5,
        calibration=(current["training_runs"] // 2) * 10,
        evaluation=current["evaluation_runs"] * 11,
        report_examples=current["comparison_arms"] * 13,
    )
    return dict(
        **current,
        full_cycle_max_dockings=sum(costs.values()),
        maximum_by_stage=costs,
        example_checked=source is not None,
        active_locks=active,
        present_markers=present,
        next_stage=None if active else pending,
        note="Upper bounds before cache reuse, excluding preparation of the input example. "
        "Markers indicate progress only. Audit verifies the complete cycle.",
    )


def invoke(*args):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OPENAI_", "AZURE_OPENAI_", "CODEX_"))
    }
    env["PYTHONPATH"] = os.pathsep.join([str(SCRIPTS.parent / "src"), env.get("PYTHONPATH", "")])
    cmd = [sys.executable, "-u", *map(str, args)]
    print("RUN", Path(cmd[2]).name, cmd[3], flush=True)
    subprocess.run(cmd, env=env, check=True)


def run(root, split, source, stage, workers, suffix=""):
    if stage not in STAGES or (suffix and (not suffix.isdigit() or len(suffix) > 3)):
        raise ValueError("Unexpected stage or experiment suffix")
    if stage in ("report", "audit") and source is None:
        raise ValueError("Use --example with an archived local ABL1 run for the report")
    study, control = root / ("study" + suffix), root / ("control" + suffix)
    if stage == "plan":
        print(json.dumps(preview(root, split, source, study, control), indent=2))
        return
    audit = stage == "audit"
    qa = root / "qa"
    if not audit:
        root.mkdir(parents=True, exist_ok=True)
        qa.mkdir(exist_ok=True)
    with (root / ".cycle.lock").open("r" if audit else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = plan(split)
        file = root / "cycle.json"
        current["study"] = study.name
        if file.exists():
            freeze(file, current, audit=True)
        example = example_inputs(source) if source is not None else None
        freeze(file, current, audit=audit)
        if example is not None:
            freeze(root / "example.json", example, audit=audit)
        print(
            "LOCAL",
            current["waves"],
            "waves",
            current["training_runs"],
            "training runs",
            current["evaluation_runs"],
            "evaluation runs per complete cycle",
            flush=True,
        )
        common = ["--split", split, "--workers", workers]

        def primary(action):
            invoke(SCRIPTS / "run_rsi_study.py", action, "--output", study, *common)

        def reference(action):
            invoke(
                SCRIPTS / "compare_rsi_collection.py",
                action,
                "--study",
                study,
                "--output",
                control,
                *common,
            )

        if not audit:
            if stage == "train" or not (study / f"policies/v{current['waves'] + 2}.json").exists():
                primary("train")
            if stage == "train" or not (control / "policy.json").exists():
                reference("train")
            if stage == "train":
                return
            if stage == "validate" or not (study / "selection.json").exists():
                primary("validate")
            if stage == "validate":
                return
            if not (study / "reserved.json").exists():
                primary("reserved")
            if not (control / "reserved.json").exists():
                reference("evaluate")
        primary("audit")
        reference("audit")
        if stage == "evaluate":
            return
        if not audit and not (root / "abl1/results.json").exists():
            invoke(
                SCRIPTS / "compare_rsi_abl1.py",
                "--source",
                source,
                "--study",
                study,
                "--control",
                control,
                "--output",
                root,
            )
        invoke(
            SCRIPTS / "compare_rsi_abl1.py",
            "--audit",
            "--source",
            source,
            "--study",
            study,
            "--control",
            control,
            "--output",
            root,
        )
        for row in read(root / "abl1/results.json"):
            loc = root / "experiments" / row["name"]
            if not audit and not (loc / "report").exists():
                invoke(
                    "-m",
                    "ligand_opt",
                    "export-bundle",
                    loc,
                    "--assays",
                    read(loc / "protocol.json")["task"]["target"]["assays"],
                    "--output",
                    loc / "report",
                )
            invoke(SCRIPTS / "check_molecular_report.py", loc / "report")
        proofs = []
        for role in ("experience", "validation", "reserved"):
            dest = qa / f"replay-{role}.json"
            # Always run the replay on independent scratch paths. A mismatch never overwrites
            # earlier evidence, and an interrupted proof never becomes an input to the report.
            with tempfile.TemporaryDirectory(dir=qa) as tmp:
                proof = Path(tmp) / "proof.json"
                invoke(
                    SCRIPTS / "check_rsi_decisions.py",
                    role,
                    "--root",
                    study,
                    control,
                    "--workers",
                    workers,
                    "--output",
                    proof,
                )
                freeze(dest, read(proof), audit=audit)
            proofs.append(dest)
        release = root / "release"
        if not audit and not release.exists():
            with tempfile.TemporaryDirectory(dir=root) as temporary:
                staged = Path(temporary).with_suffix(".verified")
                try:
                    invoke(
                        SCRIPTS / "build_rsi_report.py",
                        "--study",
                        study,
                        "--control",
                        control,
                        "--replay",
                        *proofs,
                        "--output",
                        staged,
                    )
                    invoke(SCRIPTS / "check_rsi_report.py", staged)
                    staged.rename(release)
                except Exception:
                    if staged.exists():
                        print("Unpublished report retained for diagnosis", staged, file=sys.stderr)
                    raise
        else:
            invoke(SCRIPTS / "check_rsi_report.py", release)
        index = read(release / "studio.json")
        selected = read(study / "selection.json")
        if (
            index["study"] != study.name
            or any(sha256(study / k) != v for k, v in index["bindings"].items())
            or load_policy(release / "policy.json")["sha256"] != selected["policy"]
        ):
            raise ValueError("Report does not match the verified study")
        print("VERIFIED", release / "index.html", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--example", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument(
        "--suffix", default="", help="An optional numeric run suffix shared by study and control."
    )
    a = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires normal Python assertions")
    run(
        a.output.resolve(),
        a.split.resolve(),
        a.example.resolve() if a.example else None,
        a.stage,
        a.workers,
        a.suffix,
    )
