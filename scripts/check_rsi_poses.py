"""Exercise the linked 3-D overlays, exact downloads and PDF without network access."""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright
from rdkit import Chem

from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256 as sha
from ligand_opt.utils import write_json as write


def check(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    rows = read(root / "analysis.json")["rows"]
    assert len(rows) > 1 and rows[0]["cid"] == "c0000"
    best = max(rows[1:], key=lambda r: min(r["gain_2026"], r["gain_2030"]))
    lead = best["cid"]
    with (root / "poses.csv").open(newline="") as f:
        entries = list(csv.DictReader(f))
    assert [r["cid"] for r in rows] == [r["cid"] for r in entries]
    assert all(sha(root / k) == v for k, v in read(root / "manifest.json").items())
    sdf = list(Chem.SDMolSupplier(str(root / "poses.sdf")))
    assert len(sdf) == 2 * len(rows)
    for n, row in enumerate(rows):
        for j, seed in enumerate((2026, 2030)):
            mol = sdf[2 * n + j]
            assert (
                mol.GetConformer().Is3D()
                and mol.GetProp("candidate_id") == row["cid"]
                and mol.GetIntProp("seed") == seed
            )
            assert (
                Chem.MolToSmiles(mol) == row["smiles"]
                and abs(mol.GetDoubleProp("core_rmsd_A") - row[f"rmsd_{seed}_A"]) < 1e-9
            )
    errors = []
    widths = [320, 390, 768, 1360]
    with sync_playwright() as pw:
        b = launch_chromium(pw)
        p = b.new_page(offline=True, locale="zh-CN", viewport={"width": 1360, "height": 959})
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith(("https:", "http:")) else None,
        )
        p.goto((root / "index.html").as_uri() + "#" + lead)
        p.wait_for_selector("canvas")
        p.evaluate("document.fonts.ready")
        assert p.locator("#choose").input_value() == lead
        assert f"{best['pair_rmsd_A']:.2f}" in p.locator("#summary").inner_text()
        for w in widths:
            p.set_viewport_size(dict(width=w, height=927))
            p.evaluate("new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
            bad = p.evaluate(
                """Array.from(document.querySelectorAll("article,header,label,.nav,.bar,button,#workspace,#result,#smiles,.stats div,.downloads,footer")).filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>[el.tagName,el.className,el.scrollWidth,el.clientWidth])"""
            )
            assert not bad, (w, bad)
            if w in (390, 1360):
                p.screenshot(path=out / f"view-{w}.png")
        c = p.locator("#scene")

        def snap():
            return c.evaluate("el=>el.toDataURL()")

        before = snap()
        assert len(before) > 5000
        for btn in ["in", "out", "reference", "first", "core"]:
            a = snap()
            p.click("#" + btn)
            assert snap() != a, btn
        p.click("#second")
        assert p.locator("#second").is_checked()
        for btn in ["reference", "first", "core"]:
            p.click("#" + btn)
        p.click("#reset")
        c.press("ArrowRight")
        assert snap() != before
        rect = c.bounding_box()
        x = rect["x"] + 90
        y = rect["y"] + 90
        a = snap()
        p.mouse.move(x, y)
        p.mouse.down()
        p.mouse.move(x + 100, y + 60, steps=6)
        p.mouse.up()
        assert snap() != a
        p.click("#reset")
        p.click("#parent")
        assert p.locator("#choose").input_value() == "c0000"
        p.click("#closest")
        assert p.locator("#choose").input_value() == lead
        for k, predicate in [
            ("all", lambda r: True),
            (
                "near",
                lambda r: r["cid"] != "c0000" and max(r["rmsd_2026_A"], r["rmsd_2030_A"]) <= 2,
            ),
            ("switch", lambda r: r["cid"] != "c0000" and r["pair_rmsd_A"] > 2),
            ("one", lambda r: (r["gain_2026"] >= 0.5) != (r["gain_2030"] >= 0.5)),
        ]:
            p.select_option("#filter", k)
            candidates = [r for r in rows if predicate(r)]
            for s, order in [
                ("gain", lambda r: -min(r["gain_2026"], r["gain_2030"])),
                ("pair", lambda r: r["pair_rmsd_A"]),
                ("cid", lambda r: r["cid"]),
            ]:
                p.select_option("#sort", s)
                assert p.locator("#browse button").all_text_contents() == [
                    r["cid"] for r in sorted(candidates, key=order)
                ]
            if not candidates:
                continue
            p.locator("#browse button").first.click()
            assert p.locator("#choose").input_value() == candidates[0]["cid"]
        outcomes = p.evaluate(
            """()=>Array.from(document.querySelectorAll("#choose option"),opt=>{const e=document.getElementById("choose");e.value=opt.value;e.dispatchEvent(new Event("change"));return [e.value,document.getElementById("smiles").textContent]})"""
        )
        assert outcomes == [[r["cid"], r["smiles"]] for r in rows]
        p.goto((root / "index.html").as_uri() + "#" + lead)
        p.wait_for_function('id=>document.getElementById("choose").value===id', arg=lead)
        for f in ["poses.csv", "poses.sdf", "analysis.json"]:
            with p.expect_download(timeout=5000) as ev:
                p.click(f'a[href="{f}"]')
            assert sha(ev.value.path()) == sha(root / f)
        assert not errors, errors
        p.emulate_media(media="print")
        p.pdf(path=out / "poses.pdf", format="A4", print_background=True, prefer_css_page_size=True)
        b.close()
    txt = subprocess.check_output(["pdftotext", "-layout", out / "poses.pdf", "-"], text=True)
    assert len(txt.strip().split("\f")) == 1 and lead in txt
    write(
        out / "verified.json",
        dict(
            manifest=sha(root / "manifest.json"),
            rows=len(rows),
            poses=len(sdf),
            widths=widths,
            views=12,
            downloads=3,
            errors=errors,
            print=sha(out / "poses.pdf"),
        ),
    )
    print("VERIFIED", len(rows), len(sdf), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions for the offline checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check(args.report.resolve(), args.output.resolve())
