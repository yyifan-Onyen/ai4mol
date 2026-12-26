"""Bind interrupted worker copies and trace prefixes to their completed local runs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ligand_opt.edit_policy import digest, load_policy
from ligand_opt.rsi_study import lines, read
from ligand_opt.utils import sha256, write_json


def compare(root, old):
    protocol = read(old / "protocol.json")
    policy = load_policy(old / "edit_policy.json")
    name = protocol["task"]["task_id"]
    if not old.name.startswith(name + "-") or old.is_symlink():
        raise ValueError("Unexpected partial task")
    options = [
        root / split / f"v{policy['generation']}" / name
        for split in ["experience", "validation", "reserved"]
    ]
    (new,) = [path for path in options if (path / "seal.json").is_file()]
    frozen = read(new / "protocol.json")
    if any(
        frozen[k] != v for k, v in protocol.items() if k != "started_at"
    ) or policy != load_policy(new / "edit_policy.json"):
        raise ValueError("Changed inputs or agent during recovery")
    seal = read(new / "seal.json")
    if (
        digest([seal["row"], seal["files"]]) != seal["sha256"]
        or seal["row"]["api_requests"]
        or protocol["method"] != "rsi"
    ):
        raise ValueError("Unverified recovery or unexpected API use")
    for f in ["tool_calls.jsonl", "trajectory.jsonl", "decisions.jsonl"]:
        if (old / f).is_file():
            prior = lines(old / f)
            if prior != lines(new / f)[: len(prior)]:
                raise ValueError(f"Different prior actions in {old.name} {f}")
    copies = []
    logs = read(new / "worker_calls.json")
    for file in sorted(old.rglob("docking.json")):
        key = file.parent.relative_to(old)
        latest = new / key
        if not (latest / "docking.json").exists():
            raise ValueError(f"Missing worker for {key}")
        (receipt,) = [
            r for r in logs if r["candidate"] == latest.name and r["stage"] == latest.parent.name
        ]
        if (
            sha256(file.with_name("request.json")) != receipt["request_sha256"]
            or sha256(latest / "docking.json") != receipt["result_sha256"]
            or not receipt["cache_hit"]
        ):
            raise ValueError("Repeated calculation or changed worker during recovery")
        for item in file.parent.iterdir():
            other = latest / item.name
            if (
                sha256(item) != sha256(other)
                or sha256(other) != seal["files"][other.relative_to(new).as_posix()]
            ):
                raise ValueError(f"Changed worker output {name}/{item.name}")
        copies.append(receipt["key"])
    return dict(
        root=root.name,
        partial=old.name,
        finished=new.relative_to(root).as_posix(),
        seal=seal["sha256"],
        requests=0,
        reused=copies,
    )


def check(roots):
    records = [
        compare(root, old)
        for root in roots
        for old in sorted((root / "interrupted").glob("*"))
        if old.is_dir()
    ]
    return dict(
        counts=dict(Counter(r["root"] for r in records)),
        unique_workers=len({k for r in records for k in r["reused"]}),
        copies=sum(len(r["reused"]) for r in records),
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.roots)
    if args.output.exists():
        if read(args.output) != result:
            raise ValueError("Prior recovery proof differs")
    else:
        write_json(args.output, result)
    print({k: v for k, v in result.items() if k != "records"})
