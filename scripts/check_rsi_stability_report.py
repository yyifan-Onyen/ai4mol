"""Offline validation of the post-lock ABL1 sensitivity report, structures and all matrix cells."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from rdkit import Chem
from verify_rsi_export import stability

from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def check_files(root, source):
    data = read(root / "analysis.json")
    lineage = read(source / "analysis.json")
    summary = stability(root, lineage)
    files = [
        "report.pdf",
        "analysis.json",
        "paired.csv",
        "poses.sdf",
        *(cid + ".sdf" for cid in data["candidates"]),
    ]
    manifest = read(root / "manifest.json")
    assert set(manifest) == {*files, "index.html", "protocol.json", "results.json", "workers.json"}
    assert all(not (root / p).is_symlink() and sha256(root / p) == h for p, h in manifest.items())
    members = read(root / "protocol.json")["members"]
    workers = {
        (r["cid"], r["seed"], r["effort"]): r
        for r in read(root / "workers.json")
        if r["score"] is not None
    }
    rmsd = {}
    for mol in Chem.SDMolSupplier(str(root / "poses.sdf")):
        assert mol is not None and mol.GetConformer().Is3D()
        cid = mol.GetProp("cid")
        seed, effort = mol.GetIntProp("seed"), mol.GetIntProp("effort")
        key = cid, seed, effort
        item = workers.pop(key)
        assert (
            Chem.MolToSmiles(mol) == members[cid]
            and mol.GetProp("_Name") == f"{cid}_{seed}_{effort}"
        )
        assert mol.GetIntProp("vina_seed") == item["vina_seed"]
        assert abs(mol.GetDoubleProp("score") - item["score"]) < 1e-9
        rmsd[key] = mol.GetDoubleProp("core_rmsd_A")
    assert not workers
    for row in data["rows"]:
        for field, cid in [("baseline_rmsd_A", "c0000"), ("candidate_rmsd_A", row["cid"])]:
            measured = rmsd.get((cid, row["seed"], row["effort"]))
            if measured is None:
                assert row[field] is None
            else:
                assert abs(measured - row[field]) < 1e-9
    for cid, record in data["candidates"].items():
        (mol,) = Chem.SDMolSupplier(str(root / (cid + ".sdf")))
        (pose,) = [m for m in lineage["measures"] if m["cid"] == cid and m["stage"] == "effort4"]
        assert mol.GetProp("candidate_id") == cid and Chem.MolToSmiles(mol) == members[cid]
        assert mol.GetConformer().Is3D() and mol.GetProp("selection_sha256") == data["lock"]
        assert mol.GetProp("source_pose_sha256") == pose["pose_sha256"]
        assert float(mol.GetProp("effort4_gain_kcal_mol")) == record["checks"][3] == pose["gain"]
        assert int(mol.GetProp("checks_passed")) == sum(
            x is not None and x >= 0.5 for x in record["checks"]
        )
    text = subprocess.check_output(["pdftotext", "-layout", root / "report.pdf", "-"], text=True)
    pages = text.strip().split("\f")
    assert not any(x in text for x in ("NaN", "undefined", "null", "[object Object]"))
    for cid, page in zip(data["candidates"], pages, strict=True):
        assert cid in page and "LIGOPT" in page and data["lock"][:14] in page
        assert all(str(s) in page for s in data["seeds"])
    return data, dict(
        **summary,
        poses=len(rmsd),
        pages=len(pages),
        downloads=files,
        manifest=sha256(root / "manifest.json"),
    )


def portal(browser, root, data, out, url):
    from check_rsi_report import download, local_portal, widths

    source = root.parent / "release"
    inputs = [root.parent.name, sha256(source / "manifest.json"), sha256(root / "manifest.json")]
    key = hashlib.sha256("|".join(inputs).encode()).hexdigest()[:32]
    page, errors = local_portal(browser, url)
    page.goto(url + "#harness")
    selector = f'#harness-rsi [data-stability="{key}"]'
    page.wait_for_selector(selector, timeout=16000)
    for cid, item in data["candidates"].items():
        checks = sum(v is not None and v >= 0.5 for v in item["checks"])
        passed = data["summary"][cid]["4"]["passed"]
        el = page.locator(selector + f' [data-cid="{cid}"] strong')
        assert el.inner_text().split() == [str(checks) + "/7", "·", str(passed) + "/16"]
    widths(page, out, "abl1-portal")
    files = [
        "index.html",
        "report.pdf",
        "paired.csv",
        "poses.sdf",
        *(k + ".sdf" for k in data["candidates"]),
    ]
    assert page.locator(selector + " a").count() == len(files) + 1
    for name in files:
        assert download(page, selector + f' a[download="{name}"]') == (root / name).read_bytes()
    payload = download(page, selector + ' a[download="lineages.zip"]')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = {*read(source / "manifest.json"), "manifest.json"}
        assert len(names) == len(archive.namelist()) and set(archive.namelist()) == names
        assert archive.testzip() is None
        for name in names:
            assert archive.read(name) == (source / name).read_bytes()
    assert not errors, errors
    page.close()
    return dict(
        id=key,
        downloads=files + ["lineages.zip"],
        linked_files=len(names),
        archive=hashlib.sha256(payload).hexdigest(),
        errors=errors,
    )


def browser_check(root, data, proof, out, url=None):
    from playwright.sync_api import sync_playwright

    widths = [320, 390, 768, 1360]
    errors = []
    remaining = {(r["cid"], r["seed"], r["effort"]): r for r in data["rows"]}
    last = list(data["candidates"])[-1]
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            page = browser.new_page(offline=True, locale="zh-CN", accept_downloads=True)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "request",
                lambda r: errors.append(r.url) if r.url.startswith(("https:", "http:")) else None,
            )
            page.goto((root / "index.html").as_uri() + "#" + last)
            assert page.input_value("#choice") == last
            for width in widths:
                page.set_viewport_size({"width": width, "height": 860})
                page.evaluate("document.fonts.ready")
                page.evaluate("document.images[0].decode()")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
                if width in (390, 1360):
                    page.screenshot(path=out / f"layout-{width}.png", full_page=True)
            for cid, item in data["candidates"].items():
                page.select_option("#choice", cid)
                page.evaluate("document.images[0].decode()")
                assert page.text_content("#smiles") == item["smiles"] and page.url.endswith(
                    "#" + cid
                )
                assert page.locator("#matrix button").count() == 48
                cells = page.evaluate("""() => [...document.querySelectorAll('#matrix button')].map(b=>{
                      b.click();
                      const el=k=>document.getElementById(k);
                      return [+el('seed').value,+el('effort').value,el('difference').textContent,
                       el('actual').textContent,el('picked').textContent,b.textContent,
                       b.matches('.chosen') && document.querySelectorAll('#matrix button.chosen').length===1];
                })""")
                for seed, effort, difference, actual, picked, score, selected in cells:
                    row = remaining.pop((cid, seed, effort))
                    assert (
                        selected
                        and str(row["vina_seed"]) in actual
                        and cid in picked
                        and str(seed) in picked
                    )
                    if row["gain"] is not None:
                        value = float(score.replace("−", "-"))
                        assert abs(value - row["gain"]) < 0.00051 and score in difference
                        assert ("未达到" in difference) == (not row["passed"])
                    else:
                        assert "缺少" in difference
                page.click("#next")
                assert int(page.input_value("#seed")) == data["seeds"][0]
            assert not remaining

            def pixel():
                return page.locator("#scene").evaluate("(canvas)=>canvas.toDataURL()")

            if page.locator("#scene").is_visible():
                view = pixel()
                page.press("#scene", "ArrowUp")
                assert view != pixel()
                page.click("#reset")
                assert view == pixel()
                for name in ["first", "reference", "second"]:
                    page.click("#" + name)
                assert page.is_checked("#second") and pixel() != view
                for name in ["first", "reference"]:
                    page.click("#" + name)
                assert pixel() == view
            for name in proof["downloads"]:
                with page.expect_download(timeout=10000) as event:
                    page.locator(f'a[download="{name}"]').click()
                assert event.value.suggested_filename == name and sha256(
                    event.value.path()
                ) == sha256(root / name)
            assert not errors, errors
            if url:
                proof["studio"] = portal(browser, root, data, out, url)
        finally:
            browser.close()
    result = dict(**proof, widths=widths, errors=errors)
    write_json(out / "verified.json", result)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--lineages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", help="Optional loopback Studio URL")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.report.resolve()
    print(
        json.dumps(
            browser_check(
                folder, *check_files(folder, args.lineages.resolve()), args.output, args.url
            )
        )
    )
