"""Read-only audit of completed ligopt runs. Export only selected, typed fields."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rdkit.Chem.Scaffolds import MurckoScaffold

from .chemistry import canonical
from .mcp_tools import TOOL_NAMES, enabled_tools
from .replicates import PAIRED, plan
from .utils import sha256

SPLITS = ("train", "validation", "test")


def _read(path: Path, digest: str | None = None) -> dict:
    if digest and sha256(path) != digest:
        raise ValueError(f"Archive checksum mismatch for {path.name}")
    return json.loads(path.read_text())


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _identity(value, pattern):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("Unexpected identifier")
    return value


def audit_splits(path: Path, snapshot: dict) -> dict:
    """Check separation for the bound target. Never export measurements or structures."""
    if sha256(path) != snapshot["source_sha256"] or snapshot["split"] != "train":
        raise ValueError("Assays do not match the frozen training source")
    split_counts = Counter()
    compounds, molecules, scaffolds = (defaultdict(set) for _ in range(3))
    groups, train, identities = set(), {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if row["target_id"] != snapshot["target_id"]:
                continue
            split, compound = row["split"], row["compound_id"]
            if split not in SPLITS or not compound or not row["assay_id"]:
                raise ValueError(f"Missing identity or unassigned split in row {line}")
            key = canonical(row["smiles"])
            if identities.setdefault(compound, key) != key:
                raise ValueError(f"Inconsistent compound ID at row {line}")
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=key) or "[ACYCLIC]"
            compounds[compound].add(split)
            molecules[key].add(split)
            scaffolds[scaffold].add(split)
            split_counts[split] += 1
            if row["endpoint"] not in {"IC50", "Ki", "Kd"}:
                raise ValueError(f"Unsupported endpoint at row {line}")
            groups.add((row["assay_id"], row["endpoint"]))
            value = _number(float(row["value_nm"]))
            if value <= 0:
                raise ValueError(f"Invalid value at row {line}")
            if split == "train":
                train[line] = dict(
                    source_row=line,
                    compound_id=compound,
                    smiles=key,
                    assay_id=row["assay_id"],
                    endpoint=row["endpoint"],
                    value_nm=value,
                )
    if not train or list(train.values()) != snapshot["rows"]:
        raise ValueError("Training rows do not match the run snapshot")

    def overlaps(table):
        return sum(len(splits) > 1 for splits in table.values())

    return {
        "counts": {key: split_counts[key] for key in SPLITS},
        "groups": len(groups),
        "molecules": len(molecules),
        "scaffolds": len(scaffolds),
        "overlaps": {
            "compounds": overlaps(compounds),
            "molecules": overlaps(molecules),
            "scaffolds": overlaps(scaffolds),
        },
    }


def _scores(record, baseline, selected, threshold):
    a, b = _number(record["initial_score"]), _number(record["candidate_score"])
    if not math.isclose(a - b, _number(record["improvement_kcal_mol"]), abs_tol=1e-8):
        raise ValueError("Inconsistent score delta")
    passed = selected != baseline and record["feasible"] is True and a - b >= threshold
    if record["passes_computational_assay"] is not passed:
        raise ValueError("Inconsistent computational verdict")
    return dict(baseline=a, selected=b, passed=passed)


def _trial(folder, report, summary, baseline, selected, threshold, candidates, engine):
    if report["summary_sha256"] != sha256(folder / "summary.json") or (
        selected != report["selected_candidate_id"] or baseline != report["baseline_candidate_id"]
    ):
        raise ValueError("Review does not match the submitted run")
    if report["status"] != "completed":
        raise ValueError("Review did not complete")
    assay = report["assay"]
    for cid in {baseline, selected}:
        record = report["results"][cid]
        if (
            record["candidate_id"] != cid
            or record["smiles"] != candidates[cid]["smiles"]
            or record["status"] != "ok"
            or record["scoring_function"] != engine
        ):
            raise ValueError("Review identity or scoring engine does not match the run")
    if (
        assay["scoring_function"] != engine
        or assay["feasible"] is not report["results"][selected]["feasible"]
        or assay["candidate_id"] != selected
        or assay["required_improvement_kcal_mol"] != threshold
        or assay["status"] != "ok"
        or report["seed"] == summary["seed"]
        or report["results"][selected]["score"] != assay["candidate_score"]
        or report["results"][baseline]["score"] != assay["initial_score"]
    ):
        raise ValueError("Review results do not match the frozen protocol")
    return {**_scores(assay, baseline, selected, threshold), "seed": int(report["seed"])}


def _check_worker(folder, cid, task, seed, smiles, score):
    request = _read(folder / cid / "request.json")
    result = _read(folder / cid / "docking.json")
    if (
        request.get("task") != task
        or request.get("seed") != seed % 2147483646 + 1
        or request.get("smiles") != smiles
        or result.get("status") != "ok"
        or result.get("scoring_function") != task["docking"]["scoring_function"]
        or result.get("score") != score
    ):
        raise ValueError("Worker record does not match the frozen score, settings or seed")
    rmsd = result.get("reference_pose_rmsd_angstrom")
    if rmsd is not None and _number(rmsd) < 0:
        raise ValueError("Negative reference pose RMSD")
    return rmsd


def _review(folder, protocol, summary, baseline, selected, threshold, candidates, engine):
    path = folder / "review/review.json"
    frozen = protocol.get("review_plan")
    if not path.exists():
        if frozen:
            raise ValueError("Missing paired review")
        return None
    manifest = _read(path)
    args = (summary, baseline, selected, threshold, candidates, engine)
    if frozen is None:
        if "rule" in manifest:
            raise ValueError("Missing original review plan")
        return _trial(folder, manifest, *args)

    task = protocol["task"]
    expected = plan(summary["seed"], task["docking"]["exhaustiveness"])
    ids = {baseline, selected}
    if (
        frozen != expected
        or manifest.get("rule") != PAIRED
        or manifest.get("status") != "completed"
        or manifest.get("summary_sha256") != sha256(folder / "summary.json")
        or manifest.get("protocol_sha256") != sha256(folder / "protocol.json")
        or manifest.get("docking_calls") != len(ids) * len(expected["seeds"])
        or len(manifest.get("trials", [])) != len(expected["seeds"])
    ):
        raise ValueError("Incomplete or mismatched paired review")
    search_rmsd = {}
    for cid in ids:
        search_rmsd[cid] = _check_worker(
            folder / "candidates",
            cid,
            task,
            summary["seed"],
            candidates[cid]["smiles"],
            float(candidates[cid]["score"]),
        )
    trials = []
    for i, (seed, digest) in enumerate(zip(expected["seeds"], manifest["trials"], strict=True), 1):
        sub = path.parent / f"trial_{i}"
        trial = _read(sub / "review.json", _identity(digest, r"[a-f0-9]{64}"))
        if (
            trial["seed"] != seed
            or trial["exhaustiveness"] != expected["exhaustiveness"]
            or trial["docking_calls"] != len(ids)
            or set(trial["results"]) != ids
        ):
            raise ValueError("Paired seed or effort does not match the precommitted plan")
        item = _trial(folder, trial, *args)
        for cid in ids:
            record = trial["results"][cid]
            rmsd = _check_worker(sub, cid, task, seed, record["smiles"], record["score"])
            if rmsd != record.get("reference_pose_rmsd_angstrom") or record["feasible"] is not True:
                raise ValueError("Inconsistent pose or feasibility")
            if cid == baseline:
                item["rmsd"] = rmsd
        trials.append(item)
    expected_pose = bool(protocol["reference_sha256"])
    if any(
        (r is not None) != expected_pose
        for r in [search_rmsd[baseline], *(t["rmsd"] for t in trials)]
    ):
        raise ValueError("Reference pose diagnostic inconsistent with the frozen input")
    # Expose a real paired observation to legacy readers. Its pass flag implies all passed.
    worst = min(trials, key=lambda t: t["baseline"] - t["selected"])
    return {
        **{key: worst[key] for key in ("baseline", "selected", "seed", "passed")},
        "rule": PAIRED,
        "exhaustiveness": expected["exhaustiveness"],
        "search_rmsd": search_rmsd[baseline],
        "trials": trials,
    }


def _funnel(folder, protocol, summary, candidates, selected, threshold):
    from .funnel import decision, edits, finalists, shortlist
    from .funnel import plan as selection_plan

    if protocol["method"] not in {"funnel", "iterative"}:
        if "selection_plan" in protocol or "funnel_sha256" in summary:
            raise ValueError("Unexpected selection plan for this strategy")
        return {}
    task = protocol["task"]
    frozen = selection_plan(
        protocol["seed"], task["budget"]["max_docking_evaluations"], protocol["method"]
    )
    context = None
    if (
        "edit_policy_sha256" in protocol.get("selection_plan", {})
        or (folder / "edit_policy.json").exists()
    ):
        from .edit_policy import load_policy
        from .models import Task

        if protocol["method"] != "iterative":
            raise ValueError("Unrecognized policy for search method")
        policy = load_policy(folder / "edit_policy.json")
        frozen["edit_policy_sha256"] = policy["sha256"]
        context = (policy, Task.model_validate(task), protocol["seed"])
    if protocol.get("selection_plan") != frozen or not protocol.get("review_plan"):
        raise ValueError("Missing or inconsistent selection plan")
    saved = _read(folder / "funnel.json", _identity(summary["funnel_sha256"], r"[a-f0-9]{64}"))
    events = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
    records = {r["candidate_id"]: r for r in events}
    iterative = protocol["method"] == "iterative"
    choices = [] if iterative else edits(candidates["c0000"]["smiles"])
    if (
        set(records) != set(candidates)
        or (not iterative and len(records) != len(choices) + 1)
        or summary["proposals"] != len(records) - 1
    ):
        raise ValueError("Incomplete candidate pool")
    for i in range(1, len(records)):
        cid = f"c{i:04d}"
        r = records[cid]
        ledger = candidates[cid]
        if (
            (
                not iterative
                and (r["edit"] != choices[i - 1].model_dump() or r.get("parent_id") != "c0000")
            )
            or r["status"] != ledger["status"]
            or r.get("smiles", "") != ledger["smiles"]
            or (r["status"] == "ok" and r["score"] != float(ledger["score"]))
        ):
            raise ValueError("Pool does not match candidate ledger")
    pool = [
        r
        for r in records.values()
        if not r.get("is_initial") and r["status"] in {"ok", "failed", "not_shortlisted"}
    ]
    if any(not r.get("feasible") for r in pool):
        raise ValueError("Infeasible molecule in selection pool")
    rounds = None
    if iterative:
        from .rounds import replay

        if context:
            for cid, r in records.items():
                if r["status"] == "ok":
                    if (
                        r["contacts"]
                        != _read(folder / "candidates" / cid / "docking.json")["contacts"]
                    ):
                        raise ValueError("Different parent geometry from recorded docking")
                if not r["is_initial"]:
                    from .chemistry import apply_edit
                    from .models import Edit

                    product = apply_edit(r["parent_smiles"], Edit.model_validate(r["edit"]))
                    if product != r["smiles"]:
                        raise ValueError("Wrong ranked product")
        ids, rounds = replay(frozen, records, context=context)
        logged = [
            json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()
        ]
        stages = [x for x in logged if x["stage"] in {"round_result", "round_parents"}]
        if len(stages) != len(rounds) * 2:
            raise ValueError("Missing round decision")
        for i, r in enumerate(rounds):
            start, finish = stages[2 * i : 2 * i + 2]
            if (
                start["stage"] != "round_parents"
                or start["parents"] != r["parents"]
                or start["number"] != i + 1
                or finish["stage"] != "round_result"
                or any(finish.get(k) != v for k, v in r.items())
            ):
                raise ValueError("Round decisions do not match replay")
    else:
        ids = shortlist(pool, frozen["shortlist_cap"])
    if set(ids) != {r["candidate_id"] for r in pool if r["status"] != "not_shortlisted"} or (
        summary["docking_evaluations"] != len(ids) + 1
    ):
        raise ValueError("Unexpected docking shortlist")
    base = _number(records["c0000"]["score"])
    primary = {}
    for cid in ids:
        r = records[cid]
        primary[cid] = None
        if r["status"] == "ok":
            primary[cid] = _number(r["score"])
            _check_worker(
                folder / "candidates", cid, task, protocol["seed"], r["smiles"], r["score"]
            )
    if base != summary["initial_score"]:
        raise ValueError("Incorrect first-pass baseline")
    final = finalists(frozen, primary, base, threshold)
    extra = {}
    if final:
        for cid in ["c0000", *final]:
            score = _number(_read(folder / "selection" / cid / "docking.json")["score"])
            _check_worker(
                folder / "selection",
                cid,
                task,
                frozen["selection_seed"],
                records[cid]["smiles"],
                score,
            )
            extra[cid] = score
    expected = decision(frozen, records, ids, extra, threshold, rounds)
    if (
        expected != saved
        or expected["chosen"] != selected
        or summary["selection_dockings"] != len(extra)
    ):
        raise ValueError("Finalist decision differs from the recorded evidence")
    return {"funnel": expected}


def _trace(folder, summary, snapshot):
    calls, hits, ligands, groups = [], 0, set(), set()
    exceptions = 0
    log = folder / "tool_calls.jsonl"
    frozen = {row["source_row"]: row for row in snapshot.get("rows", [])}
    if log.exists():
        with log.open() as stream:
            for index, line in enumerate(stream, 1):
                item = json.loads(line)
                name, result = item["tool"], item["result"]
                if index != item["index"] or name not in TOOL_NAMES:
                    raise ValueError("Unknown tool or broken call sequence")
                calls.append(dict(tool=name, error="error" in result))
                # A tool may successfully return a failed docking. The session counts only
                # raised tool exceptions, which it logs as an error-only response.
                if set(result) == {"error"}:
                    exceptions += 1
                if name != "search_assay_evidence" or "error" in result:
                    continue
                if (
                    not snapshot
                    or result["split"] != "train"
                    or result["target_id"] != snapshot["target_id"]
                    or result["source_sha256"] != snapshot["source_sha256"]
                ):
                    raise ValueError("Assay lookup outside training source")
                for hit in result["hits"]:
                    source = frozen.get(hit["source_row"])
                    if not source or any(hit.get(k) != v for k, v in source.items()):
                        raise ValueError("Assay hit not in snapshot")
                    hits += 1
                    ligands.add(hit["smiles"])
                    groups.add((hit["assay_id"], hit["endpoint"]))
    if (
        len(calls) != summary["tool_calls"]
        or Counter(c["tool"] for c in calls) != summary["tool_calls_by_name"]
        or exceptions != summary["tool_errors"]
        or hits != summary["evidence"]["assay_hits_returned"]
    ):
        raise ValueError("Tool ledger does not match summary")
    return calls, dict(hits=hits, ligands=len(ligands), groups=len(groups))


def archive_identity(protocol: dict) -> dict:
    target = protocol["task"]["target"]
    context = protocol.get("evidence", {})
    fields = {}
    for name, field, record, pattern in [
        ("pdb", "pdb_id", context.get("structure", {}).get("entry_id"), r"[0-9A-Za-z]{4}"),
        ("uniprot", "uniprot_id", context.get("protein", {}).get("accession"), r"[A-Z0-9]{6,10}"),
    ]:
        declared = target.get(field)
        if record and declared and str(record).upper() != str(declared).upper():
            raise ValueError(f"Conflicting {name} identifiers inside archive")
        fields[name] = _identity(record or declared, pattern) if record or declared else None
    return fields


def build_report(folder: Path, assays: Path | None = None) -> dict:
    summary = _read(folder / "summary.json")
    protocol = _read(folder / "protocol.json")
    task = protocol["task"]
    if (
        summary["status"] != "completed"
        or summary["task_id"] != task["task_id"]
        or summary["seed"] != protocol["seed"]
        or summary["method"] != protocol["method"]
        or summary["experimentally_validated"] is not False
    ):
        raise ValueError("Expected a matching completed computational run")
    with (folder / "candidates.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    selected = _identity(summary["selected_candidate_id"], r"c[0-9]+")
    candidates = {row["candidate_id"]: row for row in rows}
    initial = [r for r in rows if r["is_initial"] == "True"]
    if len(initial) != 1 or len(candidates) != len(rows) or selected not in candidates:
        raise ValueError("Invalid candidate ledger")
    base = _identity(initial[0]["candidate_id"], r"c[0-9]+")
    picked = candidates[selected]
    if (
        picked["status"] != "ok"
        or initial[0]["status"] != "ok"
        or float(initial[0]["score"]) != summary["initial_score"]
        or float(picked["score"]) != summary["best_score"]
        or picked["smiles"] != summary["best_smiles"]
    ):
        raise ValueError("Candidate scores or identity do not match summary")
    threshold = _number(task["min_improvement"])
    search = _scores(
        dict(
            initial_score=summary["initial_score"],
            candidate_score=summary["best_score"],
            feasible=picked["feasible"] == "True",
            improvement_kcal_mol=summary["improvement_kcal_mol"],
            passes_computational_assay=summary["computational_success"],
        ),
        base,
        selected,
        threshold,
    )
    engine = task["docking"]["scoring_function"]
    review = _review(folder, protocol, summary, base, selected, threshold, candidates, engine)
    snapshot, references = {}, {}
    if protocol.get("assay_evidence_sha256"):
        snapshot = _read(folder / "assay_evidence.json", protocol["assay_evidence_sha256"])
        if snapshot["split"] != "train":
            raise ValueError("Expected train-only evidence")
    if protocol.get("target_references_sha256"):
        references = _read(folder / "target_references.json", protocol["target_references_sha256"])
    expected = protocol.get("evidence", {}).get("assays")
    if snapshot and (
        not expected
        or expected["split"] != "train"
        or expected["target_id"] != snapshot["target_id"]
        or expected["rows"] != len(snapshot["rows"])
    ):
        raise ValueError("Assay snapshot disagrees with the recorded task")
    if assays and not snapshot:
        raise ValueError("Run has no bound assay snapshot")
    calls, evidence = _trace(folder, summary, snapshot)
    evidence["train"] = len(snapshot.get("rows", []))
    available = enabled_tools(protocol["failure_credit_enabled"], references, bool(snapshot))
    if any(not c["error"] and c["tool"] not in available for c in calls):
        raise ValueError("Successful call to a tool absent from the archived configuration")
    return {
        "format": "ligopt-review-1",
        **archive_identity(protocol),
        **_funnel(folder, protocol, summary, candidates, selected, threshold),
        "method": _identity(summary["method"], r"[a-z_]{1,32}"),
        "scoring": _identity(task["docking"]["scoring_function"], r"[a-z0-9_]{1,16}"),
        "seed": int(summary["seed"]),
        "baseline": base,
        "selected": selected,
        "threshold": threshold,
        "search": search,
        "review": review,
        "steps": int(summary["steps"]),
        "dockings": int(summary["docking_evaluations"]),
        "available": available,
        "calls": calls,
        "evidence": evidence,
        "dataset": audit_splits(assays, snapshot) if assays else None,
        "experimentally_validated": False,
    }


def export_report(folder: Path, output: Path, assays: Path | None = None) -> dict:
    report = build_report(folder, assays)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return {
        "report": str(output),
        "calls": len(report["calls"]),
        "review": report["review"],
        "dataset": report["dataset"],
    }
