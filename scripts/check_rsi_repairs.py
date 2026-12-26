"""Diagnostic only. Compare menu use on sealed search traces, never on the reserved split."""

import argparse
from pathlib import Path

from ligand_opt.edit_policy import load_policy
from ligand_opt.models import Task
from ligand_opt.paired_docking import PairedDocking
from ligand_opt.rsi_search import run_local
from ligand_opt.rsi_study import lines, metrics, read
from ligand_opt.utils import sha256, source_sha256, write_json


def repair(roots, output, scope="experience", versions=None):
    if scope not in {"experience", "validation"}:
        raise ValueError("Diagnostics exclude reserved cases")
    output.mkdir(exist_ok=False, parents=True)
    results = []
    for root in roots:
        for seal in sorted((root / scope).glob("v*/*/seal.json")):
            src = seal.parent
            if versions is not None and src.parent.name not in versions:
                continue
            previous = read(seal)["row"]
            if not previous["statuses"].get("constraint_failed"):
                continue
            protocol = read(src / "protocol.json")
            explore = scope == "experience"
            if previous["split"] != scope or bool(protocol.get("review_plan")) == explore:
                raise ValueError("Unexpected task role")
            policy = load_policy(src / "edit_policy.json")
            if (
                previous["policy"] != policy["sha256"]
                or sha256(src / "tool_calls.jsonl") != previous["tool_sha256"]
            ):
                raise ValueError("Wrong source for paired menu test")
            task = Task.model_validate(protocol["task"])
            engine = PairedDocking(output / "cache", task)
            for worker in read(src / "worker_calls.json"):
                if worker["stage"] != "candidates":
                    continue
                origin = root / "cache" / scope / worker["key"]
                if sha256(origin / "receipt.json") != worker["cache_sha256"]:
                    raise ValueError("Unbound worker")
                dest = engine.root / worker["key"]
                if not dest.exists():
                    dest.symlink_to(origin, target_is_directory=True)
            folder = output / root.name / src.parent.name / task.task_id
            run_local(task, folder, 2026, policy=policy, explore=explore, dock_fn=engine)
            after = metrics(folder)
            if (
                after["status"] != "completed"
                or after["api_requests"]
                or after["tool_errors"]
                or after["cached_evaluations"]
            ):
                raise ValueError("Failed to complete the original protocol")
            write_json(folder / "worker_calls.json", engine.receipts)
            results.append(
                dict(
                    task=task.task_id,
                    arm=root.name,
                    original_sha256=sha256(seal),
                    version=src.parent.name,
                    before={
                        k: previous[k]
                        for k in ["calls", "proposals", "search_cost", "valid_edits", "statuses"]
                    },
                    after=after,
                    reused=sum(log["cache_hit"] for log in engine.receipts),
                    menus=[
                        r for r in lines(folder / "decisions.jsonl") if r["stage"] == "action_menu"
                    ],
                )
            )
            print(task.task_id, previous["statuses"], "->", after["statuses"], flush=True)
    write_json(output / "results.json", dict(scope=scope, engine=source_sha256(), rows=results))
    print(len(results), "diagnostic episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--scope", choices=("experience", "validation"), default="experience")
    parser.add_argument("--versions", nargs="+")
    args = parser.parse_args()
    repair([root.resolve() for root in args.root], args.output.resolve(), args.scope, args.versions)
