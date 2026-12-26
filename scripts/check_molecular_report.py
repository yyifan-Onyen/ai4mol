"""Check offline navigation, downloads, identities, scores and print output without the API."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright
from rdkit import Chem

from ligand_opt.glue_print import launch_chromium
from ligand_opt.utils import sha256


def verify(folder: Path):
    files = json.loads((folder / "manifest.json").read_text())
    for name, digest in files.items():
        assert Path(name).name == name and sha256(folder / name) == digest, name
    report = json.loads((folder / "report.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["tool_calls_sha256"] == files["tool_calls.jsonl"]
    chosen = report["selected"]
    trials = report["review"].get("trials", [])
    with (folder / "candidates.csv").open() as f:
        rows = {r["candidate_id"]: r for r in csv.DictReader(f)}
    assert [k for k in rows if rows[k]["selected"] == "True"] == [chosen]
    for file, column in (("candidates.sdf", "score"), ("review.sdf", "review_score")):
        ids = []
        for mol in Chem.SDMolSupplier(str(folder / file)):
            assert mol is not None and mol.GetConformer().Is3D()
            cid = mol.GetProp("candidate_id")
            ids.append(cid)
            assert Chem.MolToSmiles(mol) == rows[cid]["smiles"] == mol.GetProp("SMILES")
            label = column
            if trials and file == "review.sdf":
                seed = mol.GetIntProp("run_seed")
                label = f"review_score_{seed}"
                assert seed == trials[(len(ids) - 1) % len(trials)]["seed"]
            assert float(rows[cid][label]) == mol.GetDoubleProp("score_kcal_mol")
        copies = len(trials) if trials and file == "review.sdf" else 1
        assert ids == [cid for cid in rows if rows[cid][column] for _ in range(copies)]
    pdf = subprocess.check_output(["pdftotext", str(folder / "report.pdf"), "-"], text=True)
    assert all(x in pdf for x in (chosen, "submit_candidate", "check_candidate_assay"))
    for phase in ("search", "review"):
        result = report[phase]
        delta = result["baseline"] - result["selected"]
        assert (f"{delta:+.3f}" if delta else "0.000") in pdf
    if trials:
        with (folder / "review_trials.csv").open() as stream:
            trial_rows = list(csv.DictReader(stream))
        for row, t in zip(trial_rows, trials, strict=True):
            assert int(row["seed"]) == t["seed"] and row["passed"] == str(t["passed"])
            assert float(row["delta"]) == round(t["baseline"] - t["selected"], 3)
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        page = browser.new_page(locale="zh-CN", offline=True, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request", lambda req: errors.append(req.url) if req.url.startswith("http") else None
        )
        page.goto((folder / "report.html").as_uri())
        page.wait_for_selector("#list tr.active")
        assert page.get_attribute("#list tr.active", "data-cid") == chosen
        assert page.locator(".trace").count() == audit["calls"]
        for width in (320, 390, 768, 1360):
            page.set_viewport_size({"width": width, "height": 920})
            for cid, row in rows.items():
                page.locator(f'#list [data-cid="{cid}"] button').click()
                if row["smiles"]:
                    assert page.inner_text("#smiles") == row["smiles"]
                    page.evaluate("Promise.all(Array.from(document.images, i => i.decode()))")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                    width,
                    cid,
                )
        page.check("#filter")
        assert page.locator(".trace:visible").count() == sum(
            c["tool"] in {"evaluate_candidate", "edit_ligand", "submit_candidate"}
            for c in report["calls"]
        )
        links = page.locator("#files a").all()
        assert len(links) == 5 + bool(trials) + ("edit_policy.json" in files) + (
            "advice.csv" in files
        )
        if "advice" in audit:
            advice = audit["advice"]
            assert advice["matched"] == sum(e["hint_position"] is not None for e in advice["edits"])
            with (folder / "advice.csv").open() as stream:
                for record, edit in zip(csv.DictReader(stream), advice["edits"], strict=True):
                    assert record == {k: "" if v is None else str(v) for k, v in edit.items()}
                    page.locator(f'#list [data-cid="{record["candidate"]}"] button').click()
                    note = page.locator("#note").inner_text()
                    assert ("条建议一致" if record["hint_position"] else "建议列表外") in note
        for link in links:
            name = link.get_attribute("download")
            with page.expect_download() as dl:
                link.click()
            assert sha256(dl.value.path()) == files[name]
        assert not errors, errors
        browser.close()
    print(
        f"Verified {len(rows)} rows, {audit['calls']} calls, both SDF sets, four widths, "
        f"{len(links)} embedded files, {pdf.count(chr(12))} PDF pages and {len(files)} digests."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder.resolve())
