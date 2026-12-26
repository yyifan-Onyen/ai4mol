"""Compile a verified paired study, read-only MCP replay and examples into an offline report."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from ligand_opt.edit_policy import digest, load_policy
from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_history import ARTIFACTS, BINDINGS
from ligand_opt.rsi_results import RESAMPLE_SEED, RESAMPLES, population, selection_history
from ligand_opt.rsi_study import aggregate, lines, read
from ligand_opt.utils import sha256, write_json

COHORTS = ("validation", "reserved", "stress")


def image_for(smiles):
    m = Chem.MolFromSmiles(smiles)
    draw = rdMolDraw2D.MolDraw2DCairo(580, 296)
    draw.drawOptions().padding = 0.065
    draw.drawOptions().minFontSize = 12
    draw.drawOptions().maxFontSize = 23
    draw.drawOptions().bondLineWidth = 1.9
    draw.DrawMolecule(m)
    draw.FinishDrawing()
    return "data:image/png;base64," + base64.b64encode(draw.GetDrawingText()).decode()


def export_pose(path, row):
    poses = list(Chem.SDMolSupplier(str(path)))
    if (
        len(poses) != 1
        or poses[0] is None
        or not poses[0].GetConformer().Is3D()
        or Chem.MolToSmiles(poses[0]) != row["selected_smiles"]
    ):
        raise ValueError("Invalid selected structure")
    mol = poses[0]
    mol.SetProp("_Name", row["key"])
    for key in (
        "task_id",
        "target",
        "arm",
        "scope",
        "selected",
        "search_delta",
        "worst",
        "passed",
        "selected_smiles",
        "policy",
        "tool_sha256",
    ):
        mol.SetProp(key, str(row[key]))
    output = io.StringIO()
    with Chem.SDWriter(output) as stream:
        stream.write(mol)
    return output.getvalue()


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def archive_ledger(archive, loc, key, proof, row):
    """All private raw records remain local. Never package credentials or the source dataset."""
    for name, checksum in proof["hashes"].items():
        if (
            name
            not in ("trajectory.jsonl", "tool_calls.jsonl", "decisions.jsonl", "best_ligand.sdf")
            or sha256(loc / name) != checksum
        ):
            raise ValueError("Ledger changed since deterministic replay")
    if (
        proof["policy"] != row["policy"]
        or proof["calls"] != row["calls"]
        or proof["status"] != ("completed" if row["status"] == "review_failed" else row["status"])
        or proof["frozen_workers"] != row["search_cost"] + row["review_cost"]
    ):
        raise ValueError("Mismatched replay proof")
    seal = read(loc / "seal.json")
    if seal["row"] != row or seal["sha256"] != digest([row, seal["files"]]):
        raise ValueError("Incomplete seal")
    for name in (
        "protocol.json",
        "summary.json",
        "tool_calls.jsonl",
        "decisions.jsonl",
        "trajectory.jsonl",
        "worker_calls.json",
        "seal.json",
        "review/review.json",
        "review/trial_1/review.json",
        "review/trial_2/review.json",
        "review/trial_3/review.json",
    ):
        if (loc / name).is_file():
            if name != "seal.json" and sha256(loc / name) != seal["files"][name]:
                raise ValueError("Changed trace data")
            archive.write(loc / name, f"runs/{key}/{name}")


def detail(loc, row, tools, repeats):
    records = (
        {r["candidate_id"]: r for r in lines(loc / "trajectory.jsonl")}
        if (loc / "trajectory.jsonl").exists()
        else {}
    )
    calls = lines(loc / "tool_calls.jsonl") if (loc / "tool_calls.jsonl").exists() else []
    if len(calls) != row["calls"]:
        raise ValueError("Incomplete tool trace")
    actions = []
    for c in calls:
        args, res = c["arguments"], c["result"]
        tag = args.get("candidate_id", "")
        if c["tool"] == "edit_ligand":
            tag = (
                args["parent_id"] + " → " + ", ".join(v["candidate_id"] for v in res["candidates"])
            )
        if c["tool"] == "evaluate_candidate":
            tag += " · " + (
                f"{res['score']:.3f}" if res.get("score") is not None else res.get("status", "")
            )
        tools.append(
            dict(
                key=row["key"],
                index=c["index"],
                tool=c["tool"],
                summary=tag,
                arguments_sha256=digest(args),
                result_sha256=digest(res),
                tool_sha256=row.get("tool_sha256"),
            )
        )
        actions.append([c["tool"], tag])
    if row["status"] != "completed":
        return dict(actions=actions)
    chosen = records[row["selected"]]
    path = []
    while not chosen["is_initial"]:
        edit = chosen["edit"]
        parent = records[chosen["parent_id"]]
        path.append(
            dict(
                parent=parent["candidate_id"],
                candidate=chosen["candidate_id"],
                atom=edit["atom_index"],
                operation=edit["operation"],
                fragment=edit["fragment_smiles"],
                delta=round(parent["score"] - chosen["score"], 6),
            )
        )
        chosen = parent
    checks = []
    for pos, delta in enumerate(row["trials"], 1):
        trial = read(loc / f"review/trial_{pos}/review.json")
        a, b = trial["results"]["c0000"], trial["results"][row["selected"]]
        if trial["seed"] != 2026 + pos or round(a["score"] - b["score"], 6) != delta:
            raise ValueError("Pair does not match metrics")
        record = dict(
            key=row["key"],
            seed=trial["seed"],
            baseline_score=a["score"],
            candidate_score=b["score"],
            delta=delta,
            passed=trial["assay"]["passes_computational_assay"],
            reference_rmsd_A=a.get("reference_pose_rmsd_angstrom"),
        )
        repeats.append(record)
        checks.append(record)
    initial = records["c0000"]
    selected = records[row["selected"]]
    return dict(
        actions=actions,
        checks=checks,
        initial_smiles=initial["smiles"],
        steps=path[::-1],
        baseline_score=initial["score"],
        candidate_score=selected["score"],
        similarity=round(selected["similarity"], 4),
        mw=round(selected["properties"]["mw"], 3),
        qed=round(selected["properties"]["qed"], 4),
        reference_rmsd_A=initial.get("reference_pose_rmsd_angstrom"),
    )


def gather(study, control, proofs, archive, output):
    protocol = read(study / "protocol.json")
    selection = read(study / "selection.json")
    if read(control / "protocol.json")["main"] != sha256(study / "protocol.json") or selection[
        "validation_sha256"
    ] != sha256(study / "validation.json"):
        raise ValueError("Different experiment protocols")
    arms = [f"v{n}" for n in protocol["arms"]] + ["fixed"]
    policies = {
        arm: load_policy(
            control / "policy.json" if arm == "fixed" else study / "policies" / (arm + ".json")
        )
        for arm in arms
    }
    if (
        [policies[k]["sha256"] for k in arms[:-1]] != selection["policy_hashes"]
        or policies["v" + str(selection["selected"])]["sha256"] != selection["policy"]
        or any(p["split"] != protocol["split_sha256"] for p in policies.values())
    ):
        raise ValueError("Incorrect policy lineage")
    # JSON.stringify drops negative zeros and integer-valued floats. Keep original wire bytes.
    raw_policies = {
        arm: (
            control / "policy.json" if arm == "fixed" else study / "policies" / (arm + ".json")
        ).read_text()
        for arm in arms
    }
    (output / "policy.json").write_text(raw_policies["v" + str(selection["selected"])])
    for name, root, files in (
        (
            "rolling",
            study,
            [
                *BINDINGS,
                "calibration.json",
                *[f"wave{n}.json" for n in range(1, protocol["waves"] + 1)],
                *[f"policies/{arm}.json" for arm in arms[:-1]],
            ],
        ),
        (
            "control",
            control,
            ["experience.json", "policy.json", "protocol.json", "validation.json", "reserved.json"],
        ),
    ):
        for item in files:
            archive.write(root / item, f"{name}/{item}")
    replay = {}
    for i, p in enumerate(proofs):
        value = read(p)
        if (
            value["totals"]["engine"] != protocol["engine_sha256"]
            or value["totals"]["api_requests"]
            or value["totals"]["new_dockings"]
        ):
            raise ValueError("Wrong offline replay")
        for row in value["records"]:
            if row["run"] in replay:
                raise ValueError("Duplicate replay")
            replay[row["run"]] = row
        archive.write(p, f"proofs/replay_{i}.json")
    all_rows, evals, tools, repeats, poses, images = [], [], [], [], {}, {}
    worker_calls = []
    stages = []
    for wave in range(1, protocol["waves"] + 1):
        group = read(study / f"wave{wave}.json")
        stages.append((study, group["rows"], "experience", None))
    stages.append((control, read(control / "experience.json")["rows"], "experience", None))
    for split in ("validation", "reserved"):
        for root in [study, control]:
            group = read(root / (split + ".json"))
            if root == control and group["selection_sha256"] != sha256(study / "selection.json"):
                raise ValueError("Control was not bound to the locked decision")
            stages.append((root, group["rows"], split, group["totals"]))
    for root, rows, split, totals in stages:
        for raw in rows:
            arm = "fixed" if root == control else f"v{raw['version']}"
            scope = "stress" if raw["dataset"] == "dockstring" else split
            if raw["split"] != split or not re.fullmatch(r"[a-zA-Z0-9_-]+", raw["task_id"]):
                raise ValueError("Unexpected study run")
            if split != "experience" and raw["policy"] != policies[arm]["sha256"]:
                raise ValueError("Evaluation used another policy")
            loc = root / split / f"v{raw['version']}" / raw["task_id"]
            key = scope + "__" + arm + "__" + raw["task_id"]
            archive_ledger(archive, loc, key, replay.pop(str(loc)), raw)
            receipts = read(loc / "worker_calls.json")
            worker_calls.extend(receipts)
            row = dict(raw, arm=arm, scope=scope, key=key)
            attributes = detail(loc, row, tools, repeats)
            if split != "experience":
                if row["status"] == "completed":
                    poses[key] = export_pose(loc / "candidates" / row["selected"] / "best.sdf", row)
                    for s in (attributes["initial_smiles"], row["selected_smiles"]):
                        if s not in images:
                            images[s] = image_for(s)
                evals.append(dict(row, **attributes))
            all_rows.append(row)
        if totals is not None:
            for version in sorted({r["version"] for r in rows}):
                for dataset in sorted({r["dataset"] for r in rows}):
                    sample = [
                        r for r in rows if r["version"] == version and r["dataset"] == dataset
                    ]
                    expected = totals[dataset] if root == control else totals[str(version)][dataset]
                    if aggregate(sample) != expected:
                        raise ValueError("Published counts differ from raw runs")
    if replay or len({r["key"] for r in all_rows}) != len(all_rows):
        raise ValueError("Replay set differs from the study")
    calibration = read(study / "calibration.json")
    extra = []
    for r in calibration["inputs"]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", r["task_id"]):
            raise ValueError("Unknown task")
        folder = study / "calibration" / r["task_id"]
        if sha256(folder / "seal.json") != r["calibration_sha256"]:
            raise ValueError("Changed paired calibration")
        for name in ("seal.json", "worker_calls.json"):
            archive.write(folder / name, "calibration/" + r["task_id"] + "/" + name)
        extra.extend(read(folder / "worker_calls.json"))
    if len(extra) != calibration["evaluations"]:
        raise ValueError("Calibration worker count mismatch")
    summary = {
        scope: population([r for r in evals if r["scope"] == scope], arms) for scope in COHORTS
    }
    history = selection_history(summary["validation"], selection, protocol["arms"])
    train = [r for r in all_rows if r["split"] == "experience"]
    counts = Counter()
    for row in all_rows:
        counts.update(row["statuses"])
    usages = dict(
        runs=len(all_rows),
        tools=len(tools),
        proposals=sum(r["proposals"] for r in all_rows),
        valid_edits=sum(r["valid_edits"] for r in all_rows),
        tool_errors=sum(r["tool_errors"] for r in all_rows),
        api_requests=sum(r["api_requests"] for r in all_rows),
        cached=sum(r["cached_evaluations"] for r in all_rows),
        attempts=len(worker_calls),
        calibration=len(extra),
        calibration_failed=calibration["failed"],
        workers_failed=sum(log["status"] != "ok" for log in worker_calls),
        unique=len({r["key"] for r in worker_calls + extra}),
        precomputed=sum(c["cache_hit"] for c in worker_calls + extra),
        review_pairs=len(repeats),
        statuses=dict(counts),
        failed=sum(r["status"] != "completed" for r in all_rows),
        training=len(train),
        evaluation=len(evals),
        submissions=sum(r["submissions"] for r in all_rows),
    )
    save_csv(
        output / "comparisons.csv",
        evals,
        [
            "key",
            "scope",
            "task_id",
            "target",
            "dataset",
            "arm",
            "status",
            "selected",
            "baseline_returned",
            "depth",
            "search_delta",
            "search_pass",
            "worst",
            "review_pass",
            "passed",
            "baseline_score",
            "candidate_score",
            "mw",
            "mass_delta",
            "qed",
            "similarity",
            "reference_rmsd_A",
            "proposals",
            "valid_edits",
            "calls",
            "search_cost",
            "review_cost",
            "tool_errors",
            "cached_evaluations",
            "api_requests",
            "policy",
            "tool_sha256",
            "initial_smiles",
            "selected_smiles",
        ],
    )
    save_csv(
        output / "review.csv",
        repeats,
        ["key", "seed", "baseline_score", "candidate_score", "delta", "passed", "reference_rmsd_A"],
    )
    save_csv(
        output / "tool_calls.csv",
        tools,
        ["key", "index", "tool", "summary", "arguments_sha256", "result_sha256", "tool_sha256"],
    )
    (output / "submitted.sdf").write_text("".join(poses.values()))
    return dict(
        arms=arms,
        selected="v" + str(selection["selected"]),
        protocol=protocol,
        summary=summary,
        history=history,
        bootstrap=dict(samples=RESAMPLES, seed=RESAMPLE_SEED),
        usage=usages,
        policies=policies,
    ), dict(rows=evals, poses=poses, images=images, policy_files=raw_policies)


def examples(root, report, assets, archive):
    manifest = read(root / "abl1/protocol.json")
    examples = read(root / "abl1/results.json")
    if (
        manifest["arms"] != report["arms"]
        or len(examples) != len(report["arms"])
        or manifest["engine"] != report["protocol"]["engine_sha256"]
    ):
        raise ValueError("Missing ABL1 policy")
    for path in ("abl1/protocol.json", "abl1/results.json"):
        archive.write(root / path, path)
    for name, row in zip(report["arms"], examples, strict=True):
        if row["name"] != "abl1-" + name or row["policy"] != report["policies"][name]["sha256"]:
            raise ValueError("Example policy mismatch")
        src = root / "experiments" / row["name"]
        extra = root / "abl1" / row["name"]
        high = extra / "effort4/review.json"
        initial = read(src / "candidates/c0000/request.json")["smiles"]
        if report.setdefault("abl1_start", initial) != initial:
            raise ValueError("ABL1 comparisons used different starting molecules")
        if (
            sha256(high) != row["high_sha256"]
            or sha256(src / "tool_calls.jsonl") != row["tool_sha256"]
            or read(high)["summary_sha256"] != sha256(src / "summary.json")
            or row["selected"] != read(src / "summary.json")["selected_candidate_id"]
        ):
            raise ValueError("Unbound ABL1 example")
        archive.write(high, "abl1/" + name + "/effort4.json")
        archive.write(extra / "worker_calls.json", "abl1/" + name + "/extra_workers.json")
        for tag in (
            "protocol.json",
            "summary.json",
            "worker_calls.json",
            "tool_calls.jsonl",
            "decisions.jsonl",
            "trajectory.jsonl",
            "candidates/c0000/request.json",
            "review/review.json",
            "review/trial_1/review.json",
            "review/trial_2/review.json",
            "review/trial_3/review.json",
        ):
            archive.write(src / tag, f"abl1/{name}/{tag}")
        if row["selected_smiles"] not in assets["images"]:
            assets["images"][row["selected_smiles"]] = image_for(row["selected_smiles"])
    assets["images"][initial] = image_for(initial)
    report["abl1"] = examples


def wide_examples(study, control, report, assets, archive):
    """Include all arms or none. This extra demonstration has a separate evaluation budget."""
    root = study.parent / "wide"
    if not root.exists():
        return
    plan = read(root / "protocol.json")
    rows = read(root / "results.json")
    arms = {"original": None, **{a: report["policies"][a]["sha256"] for a in report["arms"]}}
    if (
        plan["study"] != sha256(study / "protocol.json")
        or plan["control"] != sha256(control / "protocol.json")
        or plan["arms"] != arms
        or [row["arm"] for row in rows] != list(arms)
        or plan["threshold"] != report["protocol"]["threshold"]
    ):
        raise ValueError("Unbound wide example")
    assets["wide_files"] = {}
    report["finalists"] = {}
    for name in ("protocol.json", "results.json", "wide.csv", "wide.sdf"):
        archive.write(root / name, "wide/" + name)
        if name.startswith("wide."):
            assets["wide_files"][name] = (root / name).read_bytes().decode("utf-8")
    with (root / "wide.csv").open(newline="") as fp:
        listing = list(csv.DictReader(fp))
    poses = list(Chem.SDMolSupplier(str(root / "wide.sdf")))
    for row, exported, pose in zip(rows, listing, poses, strict=True):
        arm = row["arm"]
        folder = root / arm
        seal = read(folder / "seal.json")
        if (
            seal["row"] != row
            or sha256(folder / "design.json") != row["design_sha256"]
            or sha256(folder / "run/tool_calls.jsonl") != row["tool_sha256"]
            or row["policy"] != arms[arm]
            or pose is None
            or not pose.GetConformer().Is3D()
            or Chem.MolToSmiles(pose) != row["selected_smiles"]
            or pose.GetProp("arm") != arm
            or pose.GetProp("selected") != row["selected"]
            or exported
            != {
                k: json.dumps(v) if isinstance(v, list) else "" if v is None else str(v)
                for k, v in row.items()
            }
        ):
            raise ValueError("Wide report no longer matches frozen results")
        names = [
            "worker_calls.json",
            "trajectory_index.json",
            "report.json",
            "run/summary.json",
            "run/protocol.json",
            "run/tool_calls.jsonl",
            "run/decisions.jsonl",
            "run/funnel.json",
            "run/trajectory.jsonl",
            "run/review/review.json",
            "effort4/review.json",
            *(f"run/review/trial_{i}/review.json" for i in range(1, 4)),
        ]
        if row["policy"]:
            names.append("run/edit_policy.json")
        for name in names:
            if sha256(folder / name) != seal["files"][name]:
                raise ValueError("Wide trace changed")
            archive.write(folder / name, f"wide/{arm}/{name}")
        archive.write(folder / "seal.json", f"wide/{arm}/seal.json")
        full = read(folder / "report.json")
        funnel = full["funnel"]
        base = full["search"]["baseline"]
        primary = {v["id"]: v["score"] for v in funnel["shortlist"]}
        report["finalists"][arm] = [
            dict(
                id=v["id"],
                primary=round(base - primary[v["id"]], 6),
                second=round(funnel["selection_baseline"] - v["score"], 6),
            )
            for v in funnel["finalists"]
        ]
        if row["selected_smiles"] not in assets["images"]:
            assets["images"][row["selected_smiles"]] = image_for(row["selected_smiles"])
    report["wide"] = rows


def pooled_example(parent, report, assets, archive):
    """Verify the separate post-hoc capacity audit. Never add its rows to the paired study."""
    root = parent / "pool"
    if not root.exists():
        return
    from audit_rsi_pool import REVIEW, SEARCH, choose, gate

    protocol = read(root / "protocol.json")
    inputs = read(root / "inputs.json")
    result = read(root / "results.json")
    locked = read(root / "locked.json")
    sel = locked["selected"]
    plan = {**SEARCH, **REVIEW}
    if (
        protocol["inputs"] != sha256(root / "inputs.json")
        or locked["protocol"] != sha256(root / "protocol.json")
        or result["locked"] != sha256(root / "locked.json")
        or set(locked["stages"]) != set(SEARCH)
        or set(result["stages"]) != set(plan)
        or sel != result["selected"]
        or inputs["members"][sel]["smiles"] != result["smiles"]
        or inputs["arms"]
        != {r["arm"]: sha256(parent / "wide" / r["arm"] / "seal.json") for r in report["wide"]}
        or {k: list(v) for k, v in plan.items()} != {**protocol["search"], **protocol["review"]}
    ):
        raise ValueError("Unbound pooled example")
    scores = {}
    calls = []
    for key in plan:
        proof = result["stages"][key]
        path = root / (key + ".json")
        raw = read(path)
        values = raw["workers"]
        baseline = values["c0000"]["score"]
        if (
            sha256(path) != proof["sha256"]
            or (key in SEARCH and proof != locked["stages"][key])
            or (key in REVIEW and set(values) != {"c0000", sel})
            or raw["delta"].get(sel) != result["gains"][key]
            or proof["baseline"] != baseline
            or proof["evaluated"] != len(values)
            or any(
                raw["delta"][cid] != (None if v["score"] is None else baseline - v["score"])
                for cid, v in values.items()
            )
        ):
            raise ValueError("Pooled scores no longer match the worker results")
        scores[key] = raw["delta"]
        calls.extend(v["receipt"] for v in values.values())
        archive.write(path, "pool/" + path.name)
    if (
        choose({k: scores[k] for k in SEARCH}, protocol["task"]["min_improvement"])
        != (sel, locked["ranking"])
        or len(gate(scores["primary"], scores["second"], protocol["task"]["min_improvement"]))
        != result["both"]
        or calls != read(root / "workers.json")
        or len(calls) != result["calls"]
        or len({v["key"] for v in calls}) != len(calls)
    ):
        raise ValueError("Mismatched locked selection or worker receipts")
    with (root / "pool.csv").open(newline="") as fp:
        listing = list(csv.DictReader(fp))
    if [v["id"] for v in listing] != list(inputs["members"]):
        raise ValueError("Missing pooled structures")
    for row in listing:
        cid = row["id"]
        if row["smiles"] != inputs["members"][cid]["smiles"] or any(
            (float(row[k]) if row[k] else None) != values.get(cid) for k, values in scores.items()
        ):
            raise ValueError("Inconsistent pooled export")
    poses = list(Chem.SDMolSupplier(str(root / "locked.sdf")))
    for cid, mol in zip(dict.fromkeys(["c0000", sel]), poses, strict=True):
        if (
            mol is None
            or Chem.MolToSmiles(mol) != inputs["members"][cid]["smiles"]
            or not mol.GetConformer().Is3D()
        ):
            raise ValueError("Wrong pooled SDF")
    assets["pool_files"] = {}
    for name in (
        "protocol.json",
        "inputs.json",
        "workers.json",
        "locked.json",
        "results.json",
        "pool.csv",
        "locked.sdf",
    ):
        archive.write(root / name, "pool/" + name)
        if name in ("pool.csv", "locked.sdf"):
            assets["pool_files"][name] = (root / name).read_bytes().decode()
    result["seeds"] = {**protocol["search"], **protocol["review"]}
    result["baseline_smiles"] = inputs["members"]["c0000"]["smiles"]
    # Display an explicit negative example only. It is not a second selection procedure.
    if sel == "c0000" and result["both"] == 0:
        complete = [
            (min(a, b), cid, a, b)
            for cid, b in scores["second"].items()
            if cid != sel and b is not None and (a := scores["primary"][cid]) is not None
        ]
        if complete:
            low, cid, a, b = max(complete, key=lambda r: (r[0], r[2], r[1]))
            if low >= protocol["task"]["min_improvement"]:
                raise ValueError("Dual-pass candidate inconsistent with baseline-only pool")
            smiles = inputs["members"][cid]["smiles"]
            result["nearest"] = dict(id=cid, primary=a, second=b, smiles=smiles)
            assets["images"][smiles] = image_for(smiles)
    for key in ("smiles", "baseline_smiles"):
        assets["images"][result[key]] = image_for(result[key])
    report["pool"] = result


def render(dest, data, assets):
    from playwright.sync_api import sync_playwright

    template = Path(__file__).with_name("rsi_dashboard.html").read_text()
    raw = json.dumps(
        dict(**data, **assets), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    webpage = dest / "index.html"
    webpage.write_text(template.replace("/*STUDY*/", raw.replace("<", r"\u003c")))
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(locale="zh-CN", offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(webpage.as_uri())
            page.wait_for_selector("#cases tr", timeout=20000)
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            page.evaluate("Promise.all(Array.from(document.images,x=>x.decode()))")
            if errors:
                raise ValueError(str(errors))
            page.pdf(
                path=dest / "report.pdf",
                format="A4",
                print_background=True,
                prefer_css_page_size=True,
            )
            pages = page.locator(".paper").count()
            info = subprocess.check_output(
                ["pdfinfo", str(dest / "report.pdf")], env={**os.environ, "LC_ALL": "C"}, text=True
            )
            # Six comparison policies plus v0 per group of four report pages.
            expected = 4 * ((len(data["arms"]) + 4) // 6)
            expected += int("wide" in data) + int("pool" in data)
            if not re.search(rf"^Pages:\s+{pages}\s*$", info, re.M) or pages != expected:
                raise ValueError("Unexpected print layout")
        finally:
            browser.close()


def build(study, control, proofs, out):
    if out.exists() or out.is_symlink():
        raise ValueError("Use a new report directory")
    if study.parent != out.parent or control.parent != study.parent:
        raise ValueError("Study, control and report must be sibling directories")
    with tempfile.TemporaryDirectory(dir=study.parent) as temp:
        stage = Path(temp) / "staging"
        stage.mkdir()
        with zipfile.ZipFile(
            stage / "traces.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            summary, assets = gather(study, control, proofs, archive, stage)
            examples(study.parent, summary, assets, archive)
            wide_examples(study, control, summary, assets, archive)
            pooled_example(study.parent, summary, assets, archive)
            write_json(stage / "analysis.json", summary)
            # The derived summary has no source timestamp. An explicit ZipInfo avoids
            # a different trace digest every time the same files are re-verified.
            archive.writestr(
                zipfile.ZipInfo("analysis.json"),
                (stage / "analysis.json").read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )
        print("AUDITED", summary["usage"], flush=True)
        render(stage, summary, assets)
        index = dict(
            format="ligopt-rsi-report-1",
            study=study.name,
            bindings={name: sha256(study / name) for name in BINDINGS},
            downloads={name: sha256(stage / name) for name in ARTIFACTS},
        )
        if any((stage / name).stat().st_size > 64_000_000 for name in ARTIFACTS):
            raise ValueError("Studio file size limit exceeded")
        write_json(stage / "studio.json", index)
        write_json(stage / "manifest.json", {p.name: sha256(p) for p in sorted(stage.iterdir())})
        stage.rename(out)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("study", "control", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--replay", required=True, type=Path, nargs="+")
    a = p.parse_args()
    build(a.study.resolve(), a.control.resolve(), a.replay, a.output.absolute())
