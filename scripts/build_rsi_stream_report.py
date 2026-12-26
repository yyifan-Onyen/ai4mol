"""Recheck and export the development stream with one physical ledger per executed policy."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from build_rsi_report import archive_ledger, detail, export_pose, image_for, save_csv
from rdkit import Chem
from rsi_offline import attach
from run_rsi_stream import ARMS, WAVES, compare_rows, run

from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_results import RESAMPLE_SEED, RESAMPLES, paired
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def comparison(rows):
    arms = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    if sum(map(len, arms.values())) != len(rows):
        raise ValueError("Unexpected policy in comparison")
    return dict(
        scores=compare_rows(arms), paired={k: paired(arms["rolling"], arms[k]) for k in ARMS[:-1]}
    )


def groups_by_wave(root, result):
    if "arms" in result:
        if set(result["arms"]) != set(ARMS):
            raise ValueError("Incomplete frozen panel")
        groups = []
        for arm in ARMS:
            path = root / f"{arm}.json"
            if sha256(path) != result["arms"][arm]:
                raise ValueError("Changed frozen comparison")
            groups.append((arm, read(path)))
        yield 5, groups
        return
    for wave in range(1, WAVES + 1):
        path = root / f"wave{wave}.json"
        if sha256(path) != result["waves"][str(wave)]:
            raise ValueError("Changed wave")
        record = read(path)
        groups = [(k, record[k]) for k in ("rolling", "fixed") if wave < WAVES]
        groups += list(record.get("probe", {}).items())
        yield wave, groups


def bind(root, result):
    """Map logical arms to their physical runs. All shared first-wave baselines retain their IDs."""
    roles = defaultdict(list)
    observed = {}
    for w, groups in groups_by_wave(root, result):
        for label, rows in groups:
            for item in rows:
                row = dict(item)
                folder = row.pop("folder")
                if (
                    row["wave"] != w
                    or label in roles[folder]
                    or observed.setdefault(folder, row) != row
                    or Path(folder).is_absolute()
                    or ".." in Path(folder).parts
                ):
                    raise ValueError("Conflicting run identity")
                roles[folder].append(label)
    if set(roles) != set(result["seals"]):
        raise ValueError("Unaccounted execution")
    return roles, observed


def collect(root, directory, dest, archive):
    result = read(root / "results.json")
    protocol = read(root / "protocol.json")
    unseen = protocol["format"] == "ligopt-unseen-1"
    if unseen != ("arms" in result):
        raise ValueError("Wrong result format")
    roles, observed = bind(root, result)
    proof = {Path(p["run"]).relative_to(root).as_posix(): p for p in read(root / "replay.json")}
    if (
        set(proof) != set(roles)
        or sha256(root / "protocol.json") != result["protocol"]
        or sha256(root / "replay.json") != result["replay_sha256"]
        or sha256(directory / "inputs.json") != protocol["split"]
    ):
        raise ValueError("Stream or replay mismatch")
    archive.write(directory / "inputs.json", "inputs.json")
    for path in sorted([*root.glob("*.json"), *(root / "policies").glob("*.json")]):
        archive.write(path, path.relative_to(root).as_posix())
    rows, tools, pairs, poses, ledger, assets = [], [], [], [], [], {}
    efforts = set()
    for index, rel in enumerate(sorted(roles), 1):
        folder, raw, key = root / rel, observed[rel], f"s{index:04d}"
        if sha256(folder / "seal.json") != result["seals"][rel]:
            raise ValueError("Inconsistent seal")
        archive_ledger(archive, folder, key, proof[rel], raw)
        task = read(folder / "protocol.json")
        effort = task["task"]["docking"]["exhaustiveness"]
        efforts.add(effort)
        if raw["split"] == "probe" and task["review_plan"]["exhaustiveness"] != effort:
            raise ValueError("Search and review use different Vina effort")
        row = dict(**raw, key=key, arm="+".join(roles[rel]), scope=raw["split"])
        ledger.append(row)
        item = detail(folder, row, tools, pairs)
        if row["split"] != "probe":
            continue
        if row["status"] == "completed":
            poses.append(export_pose(folder / "best_ligand.sdf", row))
            for smiles in [item["initial_smiles"], row["selected_smiles"]]:
                if smiles not in assets:
                    assets[smiles] = image_for(smiles)
        for arm in roles[rel]:
            rows.append(dict(row, arm=arm, **item))
    if len(efforts) != 1 or not efforts <= {2, 4}:
        raise ValueError("Unverified Vina effort")
    (effort,) = efforts
    if protocol.get("exhaustiveness", effort) != effort:
        raise ValueError("Protocol differs from actual search settings")
    if len(tools) != result["totals"]["calls"] or len(pairs) != result["totals"]["review_pairs"]:
        raise ValueError("Incorrect ledger totals")
    scopes = {"all": rows}
    if unseen:
        targets = sorted({r["target"] for r in rows})
        if len(targets) != 11 or any(r["policy"] != protocol["policies"][r["arm"]] for r in rows):
            raise ValueError("Unexpected panel or policy")
        scopes.update({t: [r for r in rows if r["target"] == t] for t in targets})
    else:
        scopes["primary"] = [r for r in rows if r["wave"] >= 3]
        scopes.update({str(w): [r for r in rows if r["wave"] == w] for w in range(2, WAVES + 1)})
    summaries = {k: comparison(v) for k, v in scopes.items()}
    if (not unseen and summaries["all"]["scores"] != result["all_probes"]) or summaries[
        "all" if unseen else "primary"
    ]["scores"] != result["primary"]:
        raise ValueError("Changed comparison")
    save_csv(
        dest / "comparisons.csv",
        rows,
        [
            "key",
            "wave",
            "target",
            "task_id",
            "arm",
            "version",
            "policy",
            "status",
            "selected",
            "initial_smiles",
            "selected_smiles",
            "baseline_score",
            "candidate_score",
            "search_delta",
            "worst",
            "passed",
            "tool_sha256",
        ],
    )
    save_csv(
        dest / "executions.csv",
        ledger,
        [
            "key",
            "wave",
            "target",
            "task_id",
            "scope",
            "arm",
            "status",
            "policy",
            "calls",
            "proposals",
            "valid_edits",
            "search_cost",
            "review_cost",
            "shared",
            "api_requests",
            "tool_errors",
            "tool_sha256",
        ],
    )
    save_csv(
        dest / "tool_calls.csv",
        tools,
        ["key", "index", "tool", "summary", "arguments_sha256", "result_sha256", "tool_sha256"],
    )
    save_csv(
        dest / "review.csv",
        pairs,
        ["key", "seed", "baseline_score", "candidate_score", "delta", "passed"],
    )
    path = dest / "submitted.sdf"
    path.write_text("".join(poses))
    structures = list(Chem.SDMolSupplier(str(path))) if poses else []
    if len(structures) != len(poses) or any(not mol for mol in structures):
        raise ValueError("Invalid structure export")
    return dict(
        protocol=protocol,
        exhaustiveness=effort,
        totals=result["totals"],
        comparisons=summaries,
        rows=rows,
        training=protocol["budget"].get("training", 0),
        training_tasks=len({r["task_id"] for r in ledger if r["scope"] == "experience"}),
        submissions=len(poses),
        shared=result["shared_workers"],
        resamples=RESAMPLES,
        resample_seed=RESAMPLE_SEED,
    ), assets


def render(dest, data, images):
    from playwright.sync_api import sync_playwright

    raw = json.dumps(
        dict(**data, images=images), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    path = dest / "index.html"
    path.write_text(
        Path(__file__)
        .with_name("rsi_stream.html")
        .read_text()
        .replace("/*DATA*/", raw.replace("<", r"\u003c"))
    )
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(locale="zh-CN", offline=True)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "request",
                lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None,
            )
            page.goto(path.as_uri())
            page.wait_for_selector("#comparison tbody tr", timeout=15000)
            if page.locator("#comparison tbody tr").count() != len(ARMS):
                raise ValueError("Incomplete comparison")
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            page.evaluate("Promise.all(Array.from(document.images,x=>x.decode()))")
            page.pdf(
                path=dest / "report.pdf",
                format="A4",
                print_background=True,
                prefer_css_page_size=True,
            )
            info = subprocess.check_output(
                ["pdfinfo", str(dest / "report.pdf")], text=True, env={**os.environ, "LC_ALL": "C"}
            )
            if errors or not re.search(r"^Pages:\s+2\s*$", info, re.M):
                raise ValueError(f"Stream report rendering failed {errors}")
        finally:
            browser.close()


def build(root, directory, out, workers):
    if out.exists() or out.is_symlink() or root.parent != out.parent:
        raise ValueError("Use a new sibling report directory")
    if read(root / "protocol.json")["format"] == "ligopt-unseen-1":
        from run_rsi_holdout import run as audit_panel

        if root != directory.parent / "run" or directory.name != "input":
            raise ValueError("Use the original input and run folders of the frozen panel")
        audit_panel(
            "audit", Path(read(directory / "inputs.json")["excluded"]), root.parent, workers
        )
    else:
        run("audit", directory, root, workers)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        temp = Path(scratch) / "staged"
        temp.mkdir()
        with zipfile.ZipFile(
            temp / "traces.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            data, images = collect(root, directory, temp, archive)
        write_json(temp / "analysis.json", data)
        from verify_rsi_export import trials

        measured = trials(temp)
        if (
            measured["exhaustiveness"] != data["exhaustiveness"]
            or measured["review_pairs"] != data["totals"]["review_pairs"]
        ):
            raise ValueError("Export does not match the recorded review settings")
        render(temp, data, images)
        page = temp / "index.html"
        page.write_text(
            attach(
                page.read_text(),
                temp,
                (
                    "report.pdf",
                    "comparisons.csv",
                    "submitted.sdf",
                    "review.csv",
                    "executions.csv",
                    "tool_calls.csv",
                    "traces.zip",
                    "analysis.json",
                ),
            )
        )
        write_json(temp / "manifest.json", {p.name: sha256(p) for p in sorted(temp.iterdir())})
        temp.rename(out)
    print(
        "VERIFIED",
        out / "index.html",
        len(data["rows"]),
        "assignments",
        data["submissions"],
        "poses",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 33))
    opts = parser.parse_args()
    build(opts.run.resolve(), opts.inputs.resolve(), opts.output.resolve(), opts.workers)
