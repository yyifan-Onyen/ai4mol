"""Compare actual candidate pools across policies and Vina effort using sealed local events.

This is retrospective. It never reorders candidates, changes a submission, or fits a policy.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from verify_rsi_export import (
    ARMS,
    assert_matched,
    csv_bytes,
    ensure_disjoint,
    read_report,
    require,
    sha,
)

from ligand_opt.chemistry import apply_edit
from ligand_opt.models import Edit


def reconstruct(calls, row):
    """Require two complete batches of two measured edits, as in this matched study."""
    initial = calls[0]["result"]["initial"]
    require(
        calls[0]["tool"] == "get_task_state"
        and initial["candidate_id"] == "c0000"
        and initial["status"] == "ok",
        "incomplete initial state",
    )
    known = {"c0000": initial["smiles"]}
    pending = {}
    batches = []
    for call in calls[:-1]:
        name, args, res = (call[k] for k in ("tool", "arguments", "result"))
        if name == "edit_ligand":
            parent = args["parent_id"]
            require(
                not pending
                and parent in known
                and not res["unattempted_edits"]
                and len(res["candidates"]) == len(args["edits"]) == 2,
                "incomplete batch",
            )
            for edit, item in zip(args["edits"], res["candidates"], strict=True):
                cid, smi = item["candidate_id"], item["smiles"]
                require(
                    cid not in known
                    and cid not in pending
                    and smi not in known.values()
                    and item["parent_smiles"] == known[parent]
                    and item["edit"] == edit
                    and item["status"] == "pending"
                    and item["feasible"]
                    and not item["violations"]
                    and smi == apply_edit(known[parent], Edit.model_validate(edit)),
                    "edit identity",
                )
                pending[cid] = item
            batch = {p["smiles"] for p in pending.values()}
            require(len(batch) == 2, "duplicate graph")
            batches.append(batch)
        elif name == "evaluate_candidate":
            cid = args["candidate_id"]
            require(
                cid in pending
                and res["status"] == "ok"
                and res["feasible"]
                and res["candidate_id"] == cid
                and all(res[k] == pending[cid][k] for k in ["smiles", "parent_smiles", "edit"]),
                "evaluation identity",
            )
            known[cid] = pending.pop(cid)["smiles"]
        elif name == "submit_candidate":
            raise ValueError("premature submission")
    last = calls[-1]
    require(
        not pending
        and len(batches) == 2
        and len(known) == 5
        and last["tool"] == "submit_candidate",
        "incomplete acquisition",
    )
    choice = last["result"]["submitted"]
    cid = last["arguments"]["candidate_id"]
    require(
        cid == row["selected"] == choice["candidate_id"]
        and known[cid] == row["selected_smiles"] == choice["smiles"],
        "different submitted graph",
    )
    return dict(
        parent=known["c0000"],
        first=batches[0],
        pool=set(known.values()),
        selected=known[cid],
        passed=row["passed"],
    )


def trace(folder, case):
    observed = {}
    with zipfile.ZipFile(folder / "traces.zip") as z:
        for name in z.namelist():
            if not (name.startswith("runs/") and name.endswith("/seal.json")):
                continue
            key = name.split("/")[1]
            row = json.loads(z.read(name))["row"]
            data = z.read(f"runs/{key}/tool_calls.jsonl")
            require(sha(data) == row["tool_sha256"], "unbound tool data")
            observed[key] = reconstruct([json.loads(line) for line in data.splitlines()], row)
            require(
                observed[key]["parent"] == case["inputs"][row["task_id"]]["initial_smiles"],
                "wrong task",
            )
    require(len(observed) == case["counts"]["runs"], "missing physical executions")
    return {k: observed[v["key"]] for k, v in case["rows"].items()}


def compare(x, y, same_effort):
    require(
        x["parent"] == y["parent"]
        and x["parent"] in x["pool"] & y["pool"]
        and x["selected"] in x["pool"]
        and y["selected"] in y["pool"],
        "inconsistent comparison",
    )
    same = x["selected"] == y["selected"]
    missing = x["selected"] not in y["pool"] or y["selected"] not in x["pool"]
    if same and same_effort:
        require(x["passed"] == y["passed"], "same submission disagrees under identical settings")
    return dict(
        shared_first=len(x["first"] & y["first"]),
        shared_children=len(x["pool"] & y["pool"]) - 1,
        same_submission=same,
        missing_in_other_pool=missing,
        different_but_both_available=not (same or missing),
        outcome_flipped=x["passed"] != y["passed"],
        left_selected=x["selected"],
        right_selected=y["selected"],
    )


def comparisons(sets, paths):
    rows = []
    for panel in (False, True):
        assert_matched(sets[2, panel], sets[4, panel])
        tasks = sorted(t for (arm, t) in paths[2, panel] if arm == "cold")
        contrasts = [(s, "rolling", s, "fixed") for s in (4, 2)] + [
            (4, arm, 2, arm) for arm in ARMS
        ]
        for lhs, a, rhs, b in contrasts:
            for t in tasks:
                u = sets[lhs, panel]["rows"][a, t]
                v = sets[rhs, panel]["rows"][b, t]
                outcome = compare(paths[lhs, panel][a, t], paths[rhs, panel][b, t], lhs == rhs)
                rows.append(
                    dict(
                        group="holdout" if panel else "wave2" if u["wave"] == 2 else "primary",
                        target=u["target"],
                        task_id=t,
                        left=f"{a}_{lhs}",
                        right=f"{b}_{rhs}",
                        left_key=u["key"],
                        right_key=v["key"],
                        **outcome,
                    )
                )
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"], row["left"], row["right"]].append(row)
    summary = []
    for (group, left, right), chunk in sorted(grouped.items()):
        n = len(chunk)
        require(n == {"primary": 36, "wave2": 18, "holdout": 33}[group], "task balance")
        totals = {
            key: sum(r[key] for r in chunk)
            for key in (
                "same_submission",
                "missing_in_other_pool",
                "different_but_both_available",
                "outcome_flipped",
            )
        }
        require(
            sum(
                totals[k]
                for k in (
                    "same_submission",
                    "missing_in_other_pool",
                    "different_but_both_available",
                )
            )
            == n,
            "incomplete result classes",
        )
        summary.append(
            dict(
                group=group,
                left=left,
                right=right,
                tasks=n,
                same_first=sum(r["shared_first"] == 2 for r in chunk),
                same_children=sum(r["shared_children"] == 4 for r in chunk),
                same_submission_flip=sum(
                    r["same_submission"] and r["outcome_flipped"] for r in chunk
                ),
                **totals,
            )
        )
    return rows, summary


def audit(folders, output, readonly):
    sets = {k: read_report(p, k[0], panel=k[1]) for k, p in folders.items()}
    for strength in (2, 4):
        ensure_disjoint(sets[strength, False], sets[strength, True])
    paths = {k: trace(p, sets[k]) for k, p in folders.items()}
    rows, summary = comparisons(sets, paths)
    data = {"paths.csv": csv_bytes(rows), "summary.csv": csv_bytes(summary)}
    runs = sum(r["counts"]["runs"] for r in sets.values())
    meta = dict(
        format="candidate-pools-1",
        notes="Post hoc. Compare canonical products, ignoring order within batches. Parent is selectable but excluded from child counts.",
        runs=runs,
        edits=4 * runs,
        comparisons=len(rows),
        api_requests=0,
        dockings=0,
        sources={
            ("holdout" if k[1] else "stream") + str(k[0]): r["manifest"] for k, r in sets.items()
        },
        artifacts={k: sha(b) for k, b in data.items()},
    )
    data["audit.json"] = (json.dumps(meta, indent=2, allow_nan=False) + "\n").encode()
    if readonly:
        require(all((output / k).read_bytes() == v for k, v in data.items()), "changed comparison")
    else:
        require(not output.exists() and not output.is_symlink(), "use a new output path")
        with tempfile.TemporaryDirectory(dir=output.parent) as td:
            dest = Path(td) / "comparisons"
            dest.mkdir()
            for key, blob in data.items():
                (dest / key).write_bytes(blob)
            dest.rename(output)
    print("VERIFIED", runs, "runs", 4 * runs, "edits", len(rows), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("stream2", "holdout2", "stream4", "holdout4", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    folders = {
        (e, p): getattr(args, ("holdout" if p else "stream") + str(e)).resolve()
        for e in (2, 4)
        for p in (False, True)
    }
    audit(folders, args.output, args.audit)
