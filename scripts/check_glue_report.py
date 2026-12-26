"""Audit an existing run, all model views, downloads and two-page PDF, offline."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

from ligand_opt.glue_print import launch_chromium
from ligand_opt.utils import sha256


def verify(output: Path):
    result = json.loads((output / "results.json").read_text())
    assert result["status"] == "completed"
    for name, digest in result["artifacts"].items():
        assert sha256(output / name) == digest, name
    events = list(map(json.loads, (output / "stages.jsonl").read_text().splitlines()))
    assert events[-1]["stage"] == "completed"
    assert [e["stage"] for e in events[-7:]] == [
        "holdout",
        "openfold3",
        "local_check",
        "paired_vina",
        "report_html",
        "report_pdf",
        "completed",
    ]
    review = result["review"]
    assert review == json.loads((output / "review.json").read_text())
    text = subprocess.check_output(["pdftotext", str(output / "CRBN_YY1.pdf"), "-"], text=True)
    assert len([p for p in text.split("\f") if p.strip()]) == 2
    table = {r["candidate_id"]: r for r in result["candidates"]}
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        page = browser.new_page(locale="zh-CN", offline=True, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        page.goto((output / "report.html").as_uri())
        page.wait_for_selector("#table tr")
        assert page.locator("#table tr").count() == len(table)
        for selector, cid in [
            ("#recommended", review["recommended"]),
            ("#primary", result["ternary_selected"]),
            ("#binary", result["binary_submitted"]),
        ]:
            assert page.inner_text(selector) == (table[cid]["name"] if cid else "暂无")
        for width in (320, 390, 768, 1360):
            page.set_viewport_size({"width": width, "height": 980})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        for cutoff in ("3.5", "4.5", "4.0"):
            page.click(f'button[data-cut="{cutoff}"]')
            n = sum(
                min(r[f"valid_{cutoff}A_seed_{s}"] for s in [17, 101]) >= 2
                for r in table.values()
                if r["site"]
            )
            assert f"有 {n} 个通过" in page.inner_text("#thresholdReadout")
        downloads = set()

        def check_download(selector, name):
            link = page.locator(selector)
            assert link.is_visible() and link.get_attribute("href") == name
            with page.expect_download() as download:
                link.click()
            assert sha256(download.value.path()) == sha256(output / name), name
            downloads.add(name)

        for cid, row in table.items():
            page.click(f'tr[data-key="{cid}"] button')
            assert page.inner_text("#name") == row["name"]
            assert page.inner_text("#smiles") == row["smiles"]
            for n in range(6):
                page.click(f'[data-pose="{n}"]')
                assert f"模型 {n % 3 + 1} / 3" in page.inner_text("#poseTitle")
            if row["valid_poses"]:
                check_download("#sdf", cid + ".sdf")
                check_download("#cif", cid + ".cif")
        canvas = page.locator("#canvas")
        initial = canvas.evaluate("e=>e.toDataURL()")
        canvas.press("ArrowRight")
        assert canvas.evaluate("e=>e.toDataURL()") != initial
        page.click("#reset")
        assert canvas.evaluate("e=>e.toDataURL()") == initial
        files = ["comparison.csv", "review.json", "candidates.sdf"]
        if result["passed"]:
            files.append("shortlist.sdf")
        for name in files:
            check_download(f"a[href='{name}']", name)
        assert not errors, errors
        browser.close()
    print(
        f"Verified {len(table)} molecules, {result['structures']} poses, thresholds, rotation, "
        f"four widths, {len(downloads)} offline downloads and two PDF pages."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
