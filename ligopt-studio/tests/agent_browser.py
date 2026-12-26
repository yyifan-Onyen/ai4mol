"""Read a completed local agent run in Chinese and English without starting a job."""

import argparse
import hashlib
import json
import os
import re
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


def check(run_id, port):
    assert re.fullmatch("[0-9a-f]{32}", run_id)
    url = f"http://127.0.0.1:{port}/"
    api = url + "api/research/" + run_id + "/"
    with urlopen(api + "results.json", timeout=10) as response:
        result = json.load(response)
    assert result["protocol"] == "ligopt-agent-1"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("LIGOPT_CHROMIUM"))
        for lang, width in (("zh-CN", 1320), ("en-US", 375)):
            page = browser.new_page(locale=lang, viewport=dict(width=width, height=850))
            page.set_default_timeout(9000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url + "#research/" + run_id)
            box = page.locator(".agent-outcome")
            box.wait_for()
            assert box.locator(".agent-reflection").count() == len(result["rounds"])
            assert box.locator(".agent-action").count() == sum(
                len(r["actions"]) for r in result["rounds"]
            )
            assert page.evaluate("document.documentElement.scrollWidth-innerWidth") <= 1
            links = box.locator("a[download]").evaluate_all("(a)=>a.map(x=>x.href)")
            assert api + "comparison.csv" in links and api + "results.json" in links
            for link in links:
                assert link.startswith(api)
                with urlopen(link, timeout=10) as response:
                    content = response.read()
                if link.endswith("results.json"):
                    assert json.loads(content) == result
                else:
                    key = link.removeprefix(api)
                    assert hashlib.sha256(content).hexdigest() == result["artifacts"][key]
            handoff = box.locator('a[href^="#experiments/"]')
            assert bool(handoff.count()) == bool(result["review"]["recommended"])
            if handoff.count():
                handoff.first.click()
                page.wait_for_selector('form[data-action="plan"]')
                assert page.evaluate("document.documentElement.scrollWidth-innerWidth") <= 1
            assert not errors, errors
            print(lang, width, len(links), "downloads verified")
            page.close()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    check(args.id, args.port)
