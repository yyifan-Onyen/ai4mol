"""Print the offline report in an isolated process to keep browser state out of Studio."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


def launch_chromium(pw):
    binary = os.getenv("LIGOPT_CHROMIUM")
    if not binary and not Path(pw.chromium.executable_path).exists():
        shells = sorted(
            (Path.home() / ".cache/ms-playwright").glob(
                "chromium_headless_shell-*/**/chrome-headless-shell"
            )
        )
        if shells:
            binary = str(shells[-1])
    return pw.chromium.launch(executable_path=binary)


def print_report(output: Path):
    from playwright.sync_api import sync_playwright

    pdf = output / "CRBN_YY1.pdf"
    tmp = pdf.with_suffix(".pdf.part")
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(
                locale="zh-CN", viewport={"width": 1300, "height": 1700}, offline=True
            )
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto((output / "report.html").as_uri())
            page.wait_for_selector("#table tr", timeout=10000)
            page.emulate_media(media="print")
            page.evaluate("document.querySelector('#methods').open=true")
            page.evaluate("document.fonts.ready")
            page.evaluate("draw()")
            if errors:
                raise RuntimeError("Failed to render report")
            for scale in (0.625, 0.59, 0.56, 0.53):
                page.evaluate("s=>document.body.style.zoom=String(s)", scale)
                page.pdf(
                    path=str(tmp), format="A4", print_background=True, prefer_css_page_size=True
                )
                details = subprocess.check_output(
                    ["pdfinfo", str(tmp)], env={**os.environ, "LC_ALL": "C"}, text=True
                )
                if re.search(r"^Pages:\s+2\s*$", details, re.M):
                    tmp.replace(pdf)
                    return
            raise RuntimeError("PDF layout exceeded two pages")
        finally:
            browser.close()


if __name__ == "__main__":
    print_report(Path(sys.argv[1]))
