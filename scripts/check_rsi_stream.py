"""Exercise every reported stream task and trace, offline. No workers and no model calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from rdkit import Chem

from ligand_opt.edit_policy import digest
from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def table(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def check_tables(root):
    manifest = read(root / "manifest.json")
    if set(manifest) != {
        "analysis.json",
        "index.html",
        "report.pdf",
        "comparisons.csv",
        "executions.csv",
        "review.csv",
        "tool_calls.csv",
        "submitted.sdf",
        "traces.zip",
    }:
        raise ValueError("Missing stream exports")
    for f, h in manifest.items():
        if sha256(root / f) != h:
            raise ValueError("Changed stream output")
    data = read(root / "analysis.json")
    unseen = data["protocol"]["format"] == "ligopt-unseen-1"
    calls = table(root / "tool_calls.csv")
    ledger = table(root / "executions.csv")
    rows = table(root / "comparisons.csv")
    joins = {(r["arm"], r["task_id"]): r["key"] for r in rows}
    assert len(joins) == len(rows) == len(data["rows"])
    assert all(joins[r["arm"], r["task_id"]] == r["key"] for r in data["rows"])
    assert len(ledger) == data["totals"]["tasks"] == len({r["key"] for r in ledger})
    keys = {r["key"] for r in ledger if r["scope"] == "probe"}
    assert keys == set(joins.values())
    structures = (
        list(Chem.SDMolSupplier(str(root / "submitted.sdf"))) if data["submissions"] else []
    )
    expected = {r["key"]: r for r in data["rows"] if r["status"] == "completed"}
    assert len(structures) == len(expected) == data["submissions"]
    assert {m.GetProp("_Name") for m in structures} == set(expected)
    for mol in structures:
        row = expected[mol.GetProp("_Name")]
        assert mol.GetConformer().Is3D() and Chem.MolToSmiles(mol) == row["selected_smiles"]
        assert mol.GetProp("tool_sha256") == row["tool_sha256"]
    pairs = table(root / "review.csv")
    assert len(pairs) == 3 * len(expected)
    assert {(r["key"], int(r["seed"])): float(r["delta"]) for r in pairs} == {
        (k, c["seed"]): c["delta"] for k, row in expected.items() for c in row["checks"]
    }
    indexed = {(c["key"], int(c["index"])): c for c in calls}
    assert len(indexed) == len(calls) == data["totals"]["calls"]
    seen = set()
    with zipfile.ZipFile(root / "traces.zip") as archive:
        assert not archive.testzip() and len(archive.namelist()) == len(set(archive.namelist()))
        for row in ledger:
            key = row["key"]
            f = f"runs/{key}/tool_calls.jsonl"
            raw = archive.read(f) if f in archive.namelist() else b""
            if row["tool_sha256"]:
                assert hashlib.sha256(raw).hexdigest() == row["tool_sha256"]
            assert len(raw.splitlines()) == int(row["calls"])
            for i, line in enumerate(raw.splitlines(), 1):
                item = json.loads(line)
                entry = indexed[key, i]
                assert item["index"] == i and item["tool"] == entry["tool"]
                assert digest(item["arguments"]) == entry["arguments_sha256"]
                assert digest(item["result"]) == entry["result_sha256"]
                seen.add((key, i))
    assert seen == set(indexed)
    content = subprocess.check_output(
        ["pdftotext", "-layout", str(root / "report.pdf"), "-"], text=True
    )
    pages = content.strip().split("\f")
    assert len(pages) == 2 and all(len(p) > 320 and "LIGOPT" in p for p in pages)
    title = "新靶点" if unseen else "第 3、4 波"
    assert title in pages[0] and "SHA-256" in pages[1]
    if "exhaustiveness" in data:
        assert str(data["exhaustiveness"]) in pages[0] and "搜索和复核强度" in pages[0]
    if unseen:
        assert "第 3、4 波" not in pages[0]
        assert set(data["comparisons"]) == {"all", *(r["target"] for r in rows)}
        assert all(r["policy"] == data["protocol"]["policies"][r["arm"]] for r in rows)
        assert len(ledger) == len(joins) == 132 and len(data["comparisons"]) == 12
        assert data["training"] == data["training_tasks"] == 0
    assert all(k not in content for k in ["undefined", "null", "NaN", "[object Object]"])
    return data


def browser_check(root, data, out, url=None):
    from playwright.sync_api import sync_playwright

    errors = []
    widths = [320, 390, 768, 1360]
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            p = browser.new_page(locale="zh-CN", offline=True)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "request",
                lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None,
            )
            p.goto((root / "index.html").as_uri())
            p.locator("summary").click()
            for w in widths:
                p.set_viewport_size(dict(width=w, height=890))
                p.evaluate("document.fonts.ready")
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
                if w in (390, 1360):
                    p.screenshot(path=out / f"stream-{w}.png", full_page=True)
            for key, group in data["comparisons"].items():
                p.select_option("#scope", key)
                if data["protocol"]["format"] == "ligopt-unseen-1" and key != "all":
                    assert key in p.locator("#identity").inner_text()
                    assert "95%" not in p.locator("#contrast").inner_text()
                    assert p.locator("#waves tbody tr").count() == 3
                assert p.locator("#task option").count() == group["scores"]["cold"]["tasks"]
                for i, r in enumerate(group["scores"].values()):
                    assert (
                        p.locator("#comparison tbody tr").nth(i).locator("td").nth(2).inner_text()
                        == f"{r['passed']}/{r['tasks']}"
                    )
                prior = p.locator("#task").input_value()
                p.click("#next")
                assert p.locator("#task").input_value() != prior
            p.select_option("#scope", "all")
            found = p.evaluate("""async () => {
            const get=k=>document.getElementById(k), rows=[];
            function pick(el,val){el.value=val;el.dispatchEvent(new Event("change"))}
            for(const t of get("task").options){
                pick(get("task"),t.value);
                for(const arm of get("arm").options){
                    pick(get("arm"),arm.value);
                    await Promise.all(Array.from(document.images,im=>im.decode()));
                    const q=s=>Array.from(document.querySelectorAll(s));
                    rows.push([t.value,arm.value,get("identity").textContent.split("·").pop().trim(),
                               q("#ledger li").length,q("#review tbody tr").length,q("#structures code").map(x=>x.innerText),get("policy").innerText,
                               get("conclusion").innerText,q("#peers b").length]);
                }
            }
            return rows;
            }""")
            lookup = {(x["task_id"], x["arm"]): x for x in data["rows"]}
            assert len(found) == len(lookup) and {(t, a) for t, a, *_ in found} == set(lookup)
            for t, a, k, n, m, smiles, policy, conclusion, labels in found:
                r = lookup[t, a]
                assert r["key"] == k and r["calls"] == n and r["policy"] in policy and labels == 4
                assert conclusion.startswith("联合通过。") == r["passed"]
                if r["status"] == "completed":
                    assert smiles == [r["initial_smiles"], r["selected_smiles"]] and m == 4
                else:
                    assert not smiles and m == 0
            links = p.locator("a").evaluate_all("els=>els.map(x=>x.getAttribute('href'))")
            for link in links:
                assert (
                    p.locator(link).count() == 1
                    if link.startswith("#")
                    else (root / link).is_file() and (root / link).resolve().is_relative_to(root)
                )
            embedded = p.locator("a[download]")
            assert embedded.count() == 8
            for link in embedded.all():
                name = link.get_attribute("download")
                with p.expect_download(timeout=10000) as event:
                    link.click()
                download = event.value
                assert download.suggested_filename == name and sha256(download.path()) == sha256(
                    root / name
                )
            assert not errors
            if url:
                from check_rsi_report import portal

                studio = portal(browser, root, url, out, stream=True)
        finally:
            browser.close()
    proof = dict(
        manifest=sha256(root / "manifest.json"),
        calls=data["totals"]["calls"],
        cases=len(found),
        widths=widths,
        links=links,
        errors=errors,
        structures=data["submissions"],
        pages=2,
        downloads=8,
    )
    if url:
        proof["studio"] = studio
    write_json(out / "verified.json", proof)
    return proof


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions for the offline checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", help="Optional loopback Studio URL for the read-only download checks")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.report.resolve()
    print(json.dumps(browser_check(directory, check_tables(directory), args.output, args.url)))
