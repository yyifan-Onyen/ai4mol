"""Frozen cohort, lineage and holdout boundaries for the local cross-task experiment."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from rdkit.Chem.Scaffolds import MurckoScaffold

from .chemistry import canonical
from .edit_policy import digest, features, make_policy, outcome, sites
from .models import load_task
from .molecular_audit import audit_search
from .report import build_report
from .rsi_stereo import expanded
from .utils import sha256


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return list(map(json.loads, path.read_text().splitlines()))


def checked_task(entry):
    path = Path(entry["path"])
    if sha256(path) != entry["task_sha256"]:
        raise ValueError("Task input changed")
    task = load_task(path)
    ref = task.initial_ligand.reference_sdf
    if (
        task.task_id != entry["task_id"]
        or task.target.name != entry["target"]
        or sha256(task.target.receptor_pdbqt) != entry["receptor_sha256"]
        or (sha256(ref) if ref else None) != entry["reference_sha256"]
        or canonical(task.initial_ligand.smiles) != entry["initial_smiles"]
        or MurckoScaffold.MurckoScaffoldSmiles(smiles=task.initial_ligand.smiles) != entry["murcko"]
        or task.target.references
        or task.target.assays
        or task.codex.failure_memory
    ):
        raise ValueError("Task does not match the frozen split")
    return task


def check_split(split):
    data = read(split)
    if "source_split" in data:
        origin = Path(data["source_split"])
        if sha256(origin) != data["source_split_sha256"] or "source_split" in read(origin):
            raise ValueError("Wrong stereochemistry source")
        original = check_split(origin)
        if any(data[key] != val for key, val in original.items() if key != "entries") or data[
            "entries"
        ] != expanded(original["entries"], split.parent, verify=True):
            raise ValueError("Variant missing or source split changed")
    prior = Path(data["prior_split"])
    if data["protocol"] != "ligopt-rsi-1" or sha256(prior) != data["prior_sha256"]:
        raise ValueError("Source split changed")
    sources = {(r["dataset"], r["target"]): r for r in read(prior)["entries"]}
    targets, roles, ids = {}, {}, set()
    for e in data["entries"]:
        name, key = e["task_id"], (e["dataset"], e["target"])
        role, wave = e["split"], e["wave"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", name) or name in ids:
            raise ValueError("Unsafe or repeated task ID")
        ids.add(name)
        if (
            role not in ("experience", "validation", "reserved")
            or type(wave) is not int
            or not 0 <= wave <= 18
            or (role == "experience") != (wave > 0)
            or sources[key]["split"] != role
            or sources[key]["receptor_sha256"] != e["receptor_sha256"]
            or targets.setdefault(key, (role, wave)) != (role, wave)
        ):
            raise ValueError("Unassigned or cross-split target")
        task = checked_task(e)
        for field in ("target", "receptor_sha256", "initial_smiles", "murcko"):
            value = e[field]
            if not value or roles.setdefault((field, value), role) != role:
                raise ValueError("Target, ligand or scaffold crosses split boundary")
        if (
            task.docking.scoring_function != "vina"
            or task.docking.exhaustiveness != 2
            or task.docking.conformer_fallback is not None
            or task.budget.model_dump()
            != dict(max_steps=6, max_docking_evaluations=5, candidates_per_step=2, max_proposals=12)
            or task.min_improvement != 0.5
            or task.codex.max_tool_calls != 48
        ):
            raise ValueError("Not the declared pilot budget or scoring protocol")
    waves = {r["wave"] for r in data["entries"] if r["split"] == "experience"}
    if (
        not waves
        or waves != set(range(1, max(waves) + 1))
        or {e["split"] for e in data["entries"]} != {"experience", "validation", "reserved"}
    ):
        raise ValueError("Missing generation or holdout group")
    return data


def sample(entry, folder, expected, *, fixed_collection=False):
    """Recover labels from the parent's search, without loading review files or assay labels."""
    if entry["split"] != "experience" or not 1 <= entry["wave"] <= 18:
        raise ValueError("Only experience tasks can teach a policy")
    if (folder / "review").exists():
        raise ValueError("Review artifacts are forbidden in experience runs")
    protocol, summary = read(folder / "protocol.json"), read(folder / "summary.json")
    if (
        protocol["task"] != checked_task(entry).model_dump(mode="json")
        or protocol["method"] != "rsi"
        or protocol["seed"] != 2026
        or protocol.get("review_plan")
        or summary["api_usage"]["requests"]
        or read(folder / "edit_policy.json") != expected
        or expected["generation"] != (0 if fixed_collection else entry["wave"] - 1)
    ):
        raise ValueError("Unbound training protocol")
    decision = lines(folder / "decisions.jsonl")[0]
    if (
        decision["stage"] != "freeze_policy"
        or decision["mode"] != "experience"
        or decision["sha256"] != expected["sha256"]
    ):
        raise ValueError("Wrong predecessor")
    files = ["protocol.json", "summary.json", "edit_policy.json", "decisions.jsonl"]
    files.extend(f for f in ("tool_calls.jsonl", "trajectory.jsonl") if (folder / f).exists())
    binding = dict(
        task_id=entry["task_id"],
        wave=entry["wave"],
        files={f: sha256(folder / f) for f in files},
        status=summary["status"],
    )
    observations = []
    if summary["status"] == "completed":
        audit_search(folder)
        records = {r["candidate_id"]: r for r in lines(folder / "trajectory.jsonl")}
        for row in records.values():
            if row["is_initial"]:
                continue
            parent = records[row["parent_id"]]
            edit = row["edit"]
            label = outcome(row, parent)
            if label is not None:
                keys = features(
                    sites(parent)[edit["atom_index"]], edit["operation"], edit["fragment_smiles"]
                )
                observations.append((keys, label))
    return dict(target=entry["target"], observations=observations), binding


def learn(entries, split_hash, generation, policies, run_path):
    """Refit from the union once. Never add old statistics a second time."""
    if generation != len(policies) or generation < 1:
        raise ValueError("Incomplete policy history")
    for i, p in enumerate(policies):
        if (
            p["generation"] != i
            or p["split"] != split_hash
            or p["previous"] != (policies[i - 1]["sha256"] if i else None)
        ):
            raise ValueError("Broken ancestry")
    batch, lineage, seen = [], [], set()
    for entry in sorted(entries, key=lambda x: x["task_id"]):
        if entry["split"] != "experience" or not 1 <= entry["wave"] <= generation:
            raise ValueError("Unassigned or future experience task")
        key = entry["task_id"]
        if key in seen:
            raise ValueError("Repeated experience")
        seen.add(key)
        obs, bind = sample(entry, run_path(entry), policies[entry["wave"] - 1])
        batch.append(obs)
        lineage.append(bind)
    if not batch or set(e["wave"] for e in lineage) != set(range(1, generation + 1)):
        raise ValueError("Empty experience wave")
    for policy in policies[1:]:
        prior = [b for b in lineage if b["wave"] <= policy["generation"]]
        if policy["sources"] != digest(prior):
            raise ValueError("Previously learned observations changed")
    return make_policy(split_hash, generation, policies[-1]["sha256"], batch, lineage), lineage


def metrics(folder):
    """All attempts remain in the denominator, including baseline returns and failures."""
    summary = read(folder / "summary.json")
    raw = lines(folder / "trajectory.jsonl") if (folder / "trajectory.jsonl").exists() else []
    records = {r["candidate_id"]: r for r in raw}
    selected = summary["selected_candidate_id"]
    calls = summary["tool_calls"]
    row = dict(
        status=summary["status"],
        selected=selected,
        submissions=int(selected is not None),
        baseline_returned=selected == "c0000",
        proposals=summary["proposals"],
        search_cost=summary["docking_evaluations"],
        calls=calls,
        tool_errors=summary["tool_errors"],
        cached_evaluations=summary["operations"]["cached_evaluations"],
        api_requests=summary["api_usage"]["requests"],
        review_cost=0,
        search_delta=None,
        search_pass=False,
        trials=[],
        worst=None,
        passed=False,
        valid_edits=sum(not r["is_initial"] and r["status"] == "ok" for r in records.values()),
        statuses=dict(Counter(r["status"] for r in records.values() if not r["is_initial"])),
    )
    if row["status"] != "completed":
        return row
    manifest = folder / "review/review.json"
    if manifest.is_file() and read(manifest)["status"] == "failed":
        row.update(
            status="review_failed",
            review_cost=len(list((folder / "review").glob("trial_*/c*/request.json"))),
        )
        return row
    audit = audit_search(folder)
    report = build_report(folder)
    depth, cur = 0, selected
    while cur != "c0000":
        depth += 1
        cur = records[cur]["parent_id"]
    row.update(
        search_delta=round(summary["improvement_kcal_mol"], 6),
        search_pass=report["search"]["passed"],
        depth=depth,
        tool_sha256=audit["tool_calls_sha256"],
        mass_delta=round(
            records[selected]["properties"]["mw"] - records["c0000"]["properties"]["mw"], 3
        ),
        selected_smiles=records[selected]["smiles"],
    )
    if review := report["review"]:
        trials = [round(t["baseline"] - t["selected"], 6) for t in review["trials"]]
        row.update(
            trials=trials,
            worst=min(trials),
            review_pass=review["passed"],
            passed=row["search_pass"] and review["passed"],
            review_cost=read(folder / "review/review.json")["docking_calls"],
        )
    return row


def aggregate(rows):
    by_target = defaultdict(list)
    for row in rows:
        by_target[row["target"]].append(row)

    def macro(field):
        # Keep failed tasks in the rate denominator. For delta, report missingness separately.
        vals = []
        for group in by_target.values():
            observed = [float(r[field]) for r in group if r[field] is not None]
            if observed:
                vals.append(sum(observed) / len(observed))
        return round(sum(vals) / len(vals), 6) if vals else None

    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "submissions",
            "baseline_returned",
            "passed",
            "search_pass",
            "valid_edits",
            "proposals",
            "search_cost",
            "review_cost",
            "calls",
            "tool_errors",
            "cached_evaluations",
            "api_requests",
        )
    }
    return dict(
        tasks=len(rows),
        targets=len(by_target),
        **totals,
        failed=sum(r["status"] != "completed" for r in rows),
        macro_pass=macro("passed"),
        macro_worst=macro("worst"),
        macro_search=macro("search_delta"),
        review_pairs=sum(len(r["trials"]) for r in rows),
    )


def promote(incumbent, challenger):
    """Predeclared validation rule. Reserved results never choose the deployed candidate."""
    return (
        incumbent["tasks"] == challenger["tasks"]
        and incumbent["targets"] == challenger["targets"]
        and challenger["failed"] <= incumbent["failed"]
        and not challenger["tool_errors"]
        and not challenger["cached_evaluations"]
        and not challenger["api_requests"]
        and challenger["passed"] > incumbent["passed"]
        and challenger["macro_pass"] > incumbent["macro_pass"]
        and challenger["macro_worst"] is not None
        and incumbent["macro_worst"] is not None
        and challenger["macro_worst"] >= incumbent["macro_worst"]
    )
