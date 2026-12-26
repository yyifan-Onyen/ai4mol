"""Portable local reports for reviewed, single-receptor MCP searches."""

from __future__ import annotations

import base64
import csv
import json
import shutil
import tempfile
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .glue_print import launch_chromium
from .molecular_audit import audit_search
from .report import build_report
from .utils import sha256, write_json


def _image(smiles, site=None, parent=None, edit=None):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    highlights = {}
    if site is not None and 0 <= site < mol.GetNumAtoms():
        highlights[site] = (1.0, 0.77, 0.32)
    if parent:
        base = Chem.MolFromSmiles(parent)
        rdDepictor.Compute2DCoords(base)
        ref = Chem.RWMol(base)
        idx = edit["atom_index"]
        indices = list(range(base.GetNumAtoms()))
        if edit["operation"] == "replace_atom":
            ref.GetAtomWithIdx(idx).SetAtomicNum(
                Chem.MolFromSmiles(edit["fragment_smiles"]).GetAtomWithIdx(0).GetAtomicNum()
            )
        if edit["operation"] == "remove_terminal":
            ref.RemoveAtom(idx)
            indices.remove(idx)
        match = mol.GetSubstructMatch(ref.GetMol(), useChirality=True)
        if match:
            mapping = list(zip(indices, match, strict=True))
            rdDepictor.GenerateDepictionMatching2DStructure(mol, base, atomMap=mapping)
            changed = set(range(mol.GetNumAtoms())) - set(match)
            if edit["operation"] == "replace_atom":
                changed.add(match[idx])
            highlights = {i: (0.52, 0.87, 0.77) for i in changed}
    draw = rdMolDraw2D.MolDraw2DSVG(460, 208)
    draw.drawOptions().clearBackground = False
    draw.drawOptions().padding = 0.075
    draw.drawOptions().minFontSize = 11
    draw.drawOptions().maxFontSize = 18
    draw.drawOptions().bondLineWidth = 1.8
    draw.DrawMolecule(mol, highlightAtoms=list(highlights), highlightAtomColors=highlights)
    draw.FinishDrawing()
    return "data:image/svg+xml;base64," + base64.b64encode(draw.GetDrawingText().encode()).decode()


def _structures(folder, output, records, report, review):
    paired = report["review"].get("trials", [])
    trials = (
        [
            (
                f"review/trial_{i}",
                json.loads((folder / f"review/trial_{i}/review.json").read_text()),
            )
            for i in range(1, len(paired) + 1)
        ]
        if paired
        else [("review", review)]
    )
    worst = next(row for _, row in trials if row["seed"] == report["review"]["seed"])
    fields = [
        "candidate_id",
        "parent_id",
        "step",
        "status",
        "operation",
        "atom_index",
        "fragment_smiles",
        "score",
        "delta",
        "review_score",
        "selected",
        "evidence_ids",
        "similarity",
        "mw",
        "qed",
        "logp",
        "smiles",
    ]
    if paired:
        fields.extend(f"review_score_{t['seed']}" for t in paired)
        with (output / "review_trials.csv").open("w", newline="") as stream:
            header = ["seed", "baseline", "selected", "delta", "passed", "reference_rmsd_A"]
            writer = csv.writer(stream)
            writer.writerow(header)
            for t in paired:
                writer.writerow(
                    [
                        t["seed"],
                        t["baseline"],
                        t["selected"],
                        round(t["baseline"] - t["selected"], 3),
                        t["passed"],
                        t["rmsd"],
                    ]
                )
    rows = []
    with (
        (output / "candidates.csv").open("w", newline="") as stream,
        Chem.SDWriter(str(output / "candidates.sdf")) as poses,
        Chem.SDWriter(str(output / "review.sdf")) as repeats,
    ):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cid, r in records.items():
            edit = r.get("edit") or {}
            parent = r.get("parent_id")
            score = r.get("score")
            row = {k: r.get(k) for k in fields}
            row.update({k: edit.get(k) for k in ("operation", "atom_index", "fragment_smiles")})
            row.update({k: r.get("properties", {}).get(k) for k in ("mw", "qed", "logp")})
            row.update(
                delta=round(report["search"]["baseline"] - score, 3) if score is not None else None,
                review_score=worst["results"].get(cid, {}).get("score"),
                selected=cid == report["selected"],
                evidence_ids=r.get("evidence_ids", []),
            )
            if paired:
                for _, trial in trials:
                    row[f"review_score_{trial['seed']}"] = (
                        trial["results"].get(cid, {}).get("score")
                    )
            writer.writerow(row)
            if r["status"] == "ok":
                for label, dest, value, seed in [
                    ("candidates", poses, score, report["seed"]),
                    *(
                        (label, repeats, t["results"].get(cid, {}).get("score"), t["seed"])
                        for label, t in trials
                    ),
                ]:
                    if value is None:
                        continue
                    file = folder / label / cid / "best.sdf"
                    mol = next(iter(Chem.SDMolSupplier(str(file), removeHs=False)))
                    mol.SetProp("_Name", f"{cid} · {label}")
                    mol.SetProp("candidate_id", cid)
                    mol.SetProp("SMILES", r["smiles"])
                    mol.SetProp("selected", str(row["selected"]))
                    mol.SetProp("phase", label)
                    mol.SetIntProp("run_seed", seed)
                    mol.SetDoubleProp("score_kcal_mol", value)
                    dest.write(mol)
            if row["smiles"]:
                row["image"] = _image(row["smiles"], parent=r.get("parent_smiles"), edit=edit)
                row["nf"] = Chem.MolFromSmiles(row["smiles"]).HasSubstructMatch(
                    Chem.MolFromSmarts("[#7]-[#9]")
                )
            if parent:
                row["before"] = _image(records[parent]["smiles"], edit["atom_index"])
            rows.append(row)
    return rows


def _describe(entry):
    name, args, result = entry["tool"], entry["arguments"], entry["result"]
    if set(result) == {"error"}:
        return "工具拒绝了本次请求"
    if name == "get_task_state":
        return "核对受体、约束与预算"
    if name == "edit_ligand":
        return (
            args["parent_id"] + " → " + "、".join(r["candidate_id"] for r in result["candidates"])
        )
    if name == "evaluate_candidate":
        value = f"{result['score']:.3f}" if result.get("score") is not None else result["status"]
        return result["candidate_id"] + " · " + value
    if name == "search_assay_evidence":
        return f"{result['candidate_id']} · 训练集命中 {result['hit_count']} 条"
    if name == "inspect_contact_evidence":
        return f"{result['candidate_id']} · {len(result['shared_residues'])} 个共有邻近残基"
    if name == "check_candidate_assay":
        return result["candidate_id"] + (
            " · 达到搜索阈值" if result["passes_computational_assay"] else " · 未达搜索阈值"
        )
    if name == "submit_candidate":
        return "锁定 " + result["submitted"]["candidate_id"]
    if name == "inspect_ligand":
        return result["candidate_id"] + " · 确认父分子原子编号"
    return "读取靶点记录" if "evidence_id" in result else "读取任务记录"


def _render(folder, output, audit, report):
    protocol = json.loads((folder / "protocol.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    review = json.loads((folder / "review/review.json").read_text())
    calls = list(map(json.loads, (folder / "tool_calls.jsonl").read_text().splitlines()))
    states = map(json.loads, (folder / "trajectory.jsonl").read_text().splitlines())
    records = {r["candidate_id"]: r for r in states}
    rows = _structures(folder, output, records, report, review)
    sources = sorted(
        {
            h["source_row"]
            for c in calls
            if c["tool"] == "search_assay_evidence"
            for h in c["result"].get("hits", [])
        }
    )
    write_json(output / "report.json", report)
    write_json(output / "audit.json", {**audit, "unique_assay_rows": sources})
    with (output / "tools.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["index", "tool", "observation"])
        for entry in calls:
            log.writerow([entry["index"], entry["tool"], _describe(entry)])
    for name in (
        "tool_calls.jsonl",
        "decisions.jsonl",
        "model_turns.jsonl",
        "codex_run.json",
        "edit_policy.json",
    ):
        if (folder / name).is_file():
            shutil.copyfile(folder / name, output / name)
    downloads = ["candidates.csv", "candidates.sdf", "review.sdf", "tools.csv", "report.json"]
    if "trials" in report["review"]:
        downloads.append("review_trials.csv")
    policy = None
    if (output / "edit_policy.json").is_file():
        from .edit_policy import load_policy

        weights = load_policy(output / "edit_policy.json")
        policy = {k: weights[k] for k in ("sha256", "generation", "tasks", "observations")}
        if summary["method"] == "rsi":
            policy["label"] = {
                "abl1-fixed": "固定采集对照",
                "abl1-cold": "无经验试跑",
            }.get(folder.name, "RSI v" + str(policy["generation"]))
        elif advice := audit.get("advice"):
            policy["label"] = "nano 自主选择 · v" + str(policy["generation"]) + " 建议"
            with (output / "advice.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(advice["edits"][0]))
                writer.writeheader()
                writer.writerows(advice["edits"])
            downloads.append("advice.csv")
        downloads.append("edit_policy.json")
    with (output / "tools.csv").open() as stream:
        trace = list(csv.DictReader(stream))
    payload = dict(
        report=report,
        audit=audit,
        target=summary["target"],
        date=protocol["started_at"][:10],
        effort=protocol["task"]["docking"]["exhaustiveness"],
        repeat=report["review"].get("exhaustiveness") or review["exhaustiveness"],
        policy=policy,
        usage=summary["api_usage"],
        rows=rows,
        trace=trace,
        sources=sources,
        files={name: base64.b64encode((output / name).read_bytes()).decode() for name in downloads},
    )
    template = Path(__file__).with_name("molecular_report.html").read_text()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (output / "report.html").write_text(template.replace("/*DATA*/", data.replace("<", r"\u003c")))


def _pdf(output):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(locale="zh-CN", offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((output / "report.html").as_uri())
            page.wait_for_selector("#list button", timeout=10000)
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            page.evaluate("Promise.all(Array.from(document.images, x => x.decode()))")
            if errors:
                raise RuntimeError("Report rendering failed")
            page.pdf(
                path=output / "report.pdf",
                format="A4",
                print_background=True,
                prefer_css_page_size=True,
            )
        finally:
            browser.close()


def export_bundle(folder: Path, output: Path, assays: Path | None = None):
    """Work in a sibling staging folder so failed rendering never publishes a partial bundle."""
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new report directory")
    audit = audit_search(folder, assays)
    report = build_report(folder, assays)
    if not report["review"]:
        raise ValueError("Expected a post-submission review")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ligopt-") as temp:
        work = Path(temp) / "bundle"
        work.mkdir()
        _render(folder, work, audit, report)
        _pdf(work)
        files = {f.name: sha256(f) for f in sorted(work.iterdir())}
        write_json(work / "manifest.json", files)
        work.rename(output)
    return {"directory": str(output), "artifacts": list(files), "audit": audit}
