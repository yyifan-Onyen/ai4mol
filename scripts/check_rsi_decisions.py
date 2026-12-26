"""Re-run the entire proposal controller and FastMCP. Never invoke Vina or an API here."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ligand_opt.edit_policy import digest, load_policy
from ligand_opt.models import Task
from ligand_opt.rsi_search import run_local
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, source_sha256, write_json


def replay(folder):
    protocol = read(folder / "protocol.json")
    if (
        protocol["method"] != "rsi"
        or protocol["source_sha256"] != source_sha256()
        or source_sha256(folder / "source_snapshot") != source_sha256()
    ):
        raise ValueError("Run this checker with the frozen source of the study")
    task = Task.model_validate(protocol["task"])
    policy = load_policy(folder / "edit_policy.json")
    expected = read(folder / "summary.json")
    review = bool(protocol.get("review_plan"))
    observed = []
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "replay"

        def frozen(smiles, actual, directory, seed):
            worker = folder / directory.relative_to(output)
            request = dict(
                smiles=smiles, task=actual.model_dump(mode="json"), seed=seed % 2147483646 + 1
            )
            if not worker.is_dir() or read(worker / "request.json") != request:
                raise ValueError("Replayed a new or changed docking action")
            result = read(worker / "docking.json")
            if result["status"] == "ok" and result["pose_sdf"] != str(
                (worker / "best.sdf").resolve()
            ):
                raise ValueError("Unbound archived pose")
            # The locked-pair checker reloads the two search records from the scratch
            # run. Keep original pose paths for bytewise trajectory and review comparisons.
            directory.mkdir(parents=True, exist_ok=False)
            for name in ("request.json", "docking.json"):
                shutil.copyfile(worker / name, directory / name)
            observed.append(digest(request))
            return result

        try:
            run_local(
                task,
                output,
                protocol["seed"],
                policy=policy,
                explore=not review,
                review=review,
                dock_fn=frozen,
            )
        except RuntimeError:
            failed = output / "review/review.json"
            if not failed.exists() or read(failed)["status"] != "failed":
                raise
        actual = read(output / "summary.json")
        for record, directory in ((actual, output), (expected, folder)):
            if Path(record.pop("output_directory")) != directory or record.pop("wall_seconds") < 0:
                raise ValueError("Misbound output directory or runtime")
        if actual != expected or actual["api_usage"]["requests"]:
            raise ValueError(f"Outcome changed during replay of {folder}")
        hashes = {}
        for name in ("decisions.jsonl", "trajectory.jsonl", "tool_calls.jsonl", "best_ligand.sdf"):
            original = folder / name
            current = output / name
            if (
                original.exists() != current.exists()
                or original.exists()
                and sha256(original) != sha256(current)
            ):
                raise ValueError(f"Changed {name} during replay of {folder}")
            if original.exists():
                hashes[name] = sha256(original)
        if review and actual["status"] == "completed":
            saved = read(folder / "review/review.json")
            traced = read(output / "review/review.json")
            if any(saved.get(k) != traced.get(k) for k in ("status", "docking_calls", "rule")):
                raise ValueError("Review transaction changed")
            for i in range(1, 4):
                name = f"review/trial_{i}/review.json"
                if not (folder / name).exists() and not (output / name).exists():
                    continue
                original, current = read(folder / name), read(output / name)
                original.pop("summary_sha256")
                current.pop("summary_sha256")
                if original != current:
                    raise ValueError("A review pair changed")
        if len(observed) != len(set(observed)) or len(observed) != len(
            read(folder / "worker_calls.json")
        ):
            raise ValueError("Duplicate or missed worker while replaying")
        return dict(
            run=folder.as_posix(),
            policy=policy["sha256"],
            frozen_workers=len(observed),
            calls=expected["tool_calls"],
            status=expected["status"],
            hashes=hashes,
        )


def folders(root, role):
    rows = []
    if role == "experience":
        path = root / "experience.json"
        if path.exists():
            rows = read(path)["rows"]
        else:
            for wave in range(1, read(root / "protocol.json")["waves"] + 1):
                rows.extend(read(root / f"wave{wave}.json")["rows"])
    else:
        rows = read(root / f"{role}.json")["rows"]
    paths = [root / role / f"v{row['version']}" / row["task_id"] for row in rows]
    if (
        not paths
        or len(paths) != len(set(paths))
        or any(p.resolve().parent.parent != root / role for p in paths)
    ):
        raise ValueError("Unrecognized replay manifest")
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["experience", "validation", "reserved", "all"])
    parser.add_argument("--root", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to replace replay proof")
    roles = ["experience", "validation", "reserved"] if args.role == "all" else [args.role]
    paths = [p for root in args.root for role in roles for p in folders(root.resolve(), role)]
    if len(paths) != len(set(paths)):
        raise ValueError("Repeated run")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for i, result in enumerate(pool.map(replay, paths), 1):
            records.append(result)
            if i % 25 == 0:
                print(i, len(paths), flush=True)
    totals = dict(
        runs=len(records),
        tools=sum(row["calls"] for row in records),
        replayed_workers=sum(row["frozen_workers"] for row in records),
        new_dockings=0,
        api_requests=0,
        engine=source_sha256(),
    )
    write_json(args.output, dict(totals=totals, records=records))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
