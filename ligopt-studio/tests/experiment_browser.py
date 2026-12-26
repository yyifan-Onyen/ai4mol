"""Opt-in browser test. Writes a simulated plan and launches a local Vina follow-up."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


def check(url, run, destination):
    assert urlparse(url).hostname in {"localhost", "127.0.0.1"}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("LIGOPT_CHROMIUM"))
        page = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 930})
        errors, outbound = [], []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "request",
            lambda req: outbound.append(req.url) if req.url.startswith("https:") else None,
        )
        page.set_default_timeout(12000)
        page.goto(url)
        page.locator(".experiment-open").click()
        if run:
            page.locator(f'.exp-runs a[href="#experiments/{run}"]').click()
        else:
            page.locator('[name="target"]').fill("1IEP")
            page.locator('[data-action="start"] button').click()
            page.wait_for_url("**/#experiments/*")
            run = page.url.split("/")[-1]
        page.wait_for_selector(".exp-summary", timeout=600000)
        print("First search", run, page.inner_text(".exp-summary"), flush=True)
        plan = page.locator('[data-action="plan"]')
        plan.locator("select[name=origin]").select_option("simulation")
        plan.locator("input[name=assay_id]").fill("SIMULATED-UI")
        plan.locator("input[name=pairs]").fill("3")
        plan.locator("input[name=min_fold]").fill("2")
        plan.locator("button").click()
        page.wait_for_selector("[data-sheet]")
        card = page.locator(".exp-plan").first
        with page.expect_download() as dl:
            card.locator("[data-sheet]").click()
        assert "SIMULATED" in dl.value.suggested_filename
        rows = list(csv.DictReader(dl.value.path().read_text().splitlines()))
        assert len(rows) == 6 and rows[1]["candidate_id"] != "c0000"
        for i, r in enumerate(rows):
            r.update(sample_id=f"SIM-{i}", value_nM="4" if i % 2 else "10", qc="pass")
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        card.locator("input[name=csv]").set_input_files(
            {"name": "simulated.csv", "mimeType": "text/csv", "buffer": data.getvalue().encode()}
        )
        card.locator("input[name=source]").set_input_files(
            {
                "name": "simulated.txt",
                "mimeType": "text/plain",
                "buffer": b"Synthetic software test only. Six simulated values 10,4,10,4,10,4. No experimental measurements.",
            }
        )
        with page.expect_response(
            lambda r: r.request.method == "POST" and "/api/experiments/" in r.url
        ) as response:
            card.locator("button.primary").click()
        print("Feedback response", response.value.status, flush=True)
        assert response.value.ok, response.value.text()
        page.wait_for_selector(".exp-decision")
        page.reload()
        page.wait_for_selector(".exp-decision")
        with page.expect_download() as decision:
            card.locator("[data-report]").click()
        report = json.loads(decision.value.path().read_text())
        assert report["simulated"] and report["next_parent"] == rows[1]["candidate_id"]
        assert report["paired_folds"] == [2.5] * 3
        if destination:
            decision.value.save_as(destination / "decision.json")
            page.screenshot(path=destination / "paired.png", full_page=True)
        print("Decision", report["status"], report["next_parent"], flush=True)
        page.set_viewport_size({"width": 375, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        with page.expect_response(
            lambda r: r.request.method == "POST" and "/api/experiments/" in r.url
        ) as response:
            card.locator('[data-action="next"] button').click()
        assert response.value.ok, response.value.text()
        child = response.value.json()["id"]
        page.wait_for_url("**/#experiments/" + child)
        print("Child", child, flush=True)
        if destination:
            (destination / "child.json").write_text(json.dumps({"id": child}))
        page.wait_for_selector(".exp-summary", timeout=600000)
        assert page.locator(".exp-back").get_attribute("href") == "#experiments/" + run
        assert page.locator(".exp-summary .exp-sim").count() == 1
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        print("Follow-up", page.inner_text(".exp-summary"), flush=True)
        if destination:
            page.screenshot(path=destination / "mobile.png", full_page=True)
        page.locator(".exp-back").click()
        page.wait_for_selector("[data-next]")
        assert card.locator("[data-next]").get_attribute("href") == "#experiments/" + child
        assert not outbound and not errors, (outbound, errors)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8771/")
    parser.add_argument(
        "--run", help="Existing ABL1 Studio ID. Omit to run the initial search too."
    )
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    check(args.url, args.run, args.destination)
