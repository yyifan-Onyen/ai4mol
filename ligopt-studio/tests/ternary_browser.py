"""Exercise a real CRBN–X–YY1 screen in a temporary Studio. Never add mock results to the source."""

import argparse
import csv
import io
import json
import os
import shutil
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from ligand_opt.glue_feedback import FILES, read_screen
from ligand_opt.studio import Studio
from ligand_opt.utils import sha256


def exercise(url, folder, key, choices):
    first, second = choices[:2]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("LIGOPT_CHROMIUM"))
        page = browser.new_page(locale="zh-CN", viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(9000)
        page.goto(url)
        page.wait_for_selector(".glue-preset", state="attached")
        for value in [
            "CRBN - x - YY1",
            "CRBN known protein YY1 known protein we want to find a small molecule x so that these three thinges can form a stable 3D complexes",
            "CRBN 与 YY1 三元复合物",
        ]:
            page.fill("#ask textarea[name=question]", "")
            page.fill("#ask textarea[name=question]", value)
            assert page.locator(".glue-preset[open] #run-glue").is_visible()
        page.locator(".experiment-open").click()
        page.locator(f'.exp-runs a[href="#experiments/{key}"]').click()
        page.wait_for_selector(".exp-summary table")
        assert "ABL1" not in page.inner_text(".exp-page")
        assert page.input_value("select[name=candidate]") == first["candidate_id"]
        with page.expect_download() as download:
            page.locator('.exp-summary a[href$=".cif"]').first.click()
        assert sha256(download.value.path()) == sha256(folder / (first["candidate_id"] + ".cif"))
        for width in (375, 1280):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        form = page.locator("form[data-action=plan]")
        form.locator("select[name=origin]").select_option("simulation")
        for k, v in dict(
            assay_id="SIMULATED", time_s="123", pairs="2", min_pct="65", margin_pp="10"
        ).items():
            form.locator(f"input[name={k}]").fill(v)
        form.locator(".primary").click()
        with page.expect_download() as dl:
            page.locator("[data-sheet]").click()
        assert "SIMULATED" in dl.value.suggested_filename
        rows = list(csv.DictReader(dl.value.path().read_text().splitlines()))
        assert len(rows) == 6 and rows[2]["smiles"] == first["smiles"]
        for i, r in enumerate(rows):
            r.update(sample_id=f"sim-{i}", qc="pass", value_pct=("0", "62", "70")[i % 3])
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        card = page.locator(".exp-plan").first
        for name, buf in (
            ("csv", data.getvalue().encode()),
            ("source", b"Test values only 0 62 70"),
        ):
            card.locator(f"input[name={name}]").set_input_files(
                {"name": "sim.csv", "mimeType": "text/csv", "buffer": buf}
            )
        card.locator(".primary").click()
        page.wait_for_selector(".exp-decision")
        with page.expect_download() as review:
            card.locator("[data-report]").click()
        decision = json.loads(review.value.path().read_text())
        assert decision["simulated"] and decision["status"] == "threshold_not_met"
        assert decision["next_candidate"] == second["candidate_id"]
        page.locator("form[data-action=repeat] button").click()
        page.wait_for_selector("[data-sheet]")
        page.reload()
        page.wait_for_selector("[data-sheet]")
        assert second["name"] in card.inner_text() and card.locator(".exp-sim").is_visible()
        assert not page.locator("form[data-action=next]").count()
        assert not errors, errors
        print(
            "CRBN–X–YY1 · matched prompts, 3D download, 3-arm simulated assay, decision, next molecule and reload passed"
        )
        browser.close()


def check(run):
    screen = read_screen(run)
    with TemporaryDirectory(dir=run.parent) as tmp:
        root = Path(tmp)
        key = "b" * 32
        folder = root / "runs" / ("glue_" + key)
        folder.mkdir(parents=True)
        for name in (*FILES, screen["candidate"] + ".cif"):
            shutil.copyfile(run / name, folder / name)
        marker = root / "datasets/crbn_yy1/prepared/inputs.json"
        marker.parent.mkdir(parents=True)
        shutil.copyfile(run / "inputs.json", marker)
        with Studio(Path(__file__).resolve().parents[1], root, 0) as server:
            server.journal.emit(
                key,
                "task.created",
                "parent",
                {"question": "CRBN–X–YY1", "workflow": "crbn_yy1"},
                kind="glue",
            )
            server.journal.emit(
                key,
                "task.completed",
                "report",
                json.loads((folder / "results.json").read_text()),
                status="completed",
            )
            worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            worker.start()
            try:
                exercise(f"http://127.0.0.1:{server.server_port}/", folder, key, screen["options"])
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    check(parser.parse_args().run)
