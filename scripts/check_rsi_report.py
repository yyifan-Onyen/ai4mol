"""Cross-check the portable RSI bundle, browser downloads and optional loopback Studio."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright
from rdkit import Chem

from ligand_opt.edit_policy import digest, load_policy, validate_policy
from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_history import ARTIFACTS, BINDINGS
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index_many(items):
    index = defaultdict(list)
    for r in items:
        index[r["key"]].append(r)
    return index


def confirm_pairs(r, checks, threshold):
    assert [int(c["seed"]) for c in checks] == [2027, 2028, 2029]

    def delta(row):
        return float(row["baseline_score"]) - float(row["candidate_score"])

    assert abs(delta(r) - float(r["search_delta"])) < 1e-7
    edited = r["selected"] != "c0000"
    assert (not edited) == (r["baseline_returned"] == "True")
    for c in checks:
        assert abs(delta(c) - float(c["delta"])) < 1e-7
        assert (c["passed"] == "True") == bool(edited and delta(c) >= threshold)
    assert abs(min(map(delta, checks)) - float(r["worst"])) < 1e-7
    assert (r["search_pass"] == "True") == bool(edited and delta(r) >= threshold)
    assert (r["review_pass"] == "True") == all(c["passed"] == "True" for c in checks)
    assert (r["passed"] == "True") == all(x == "True" for x in (r["search_pass"], r["review_pass"]))


def check_files(folder):
    meta = read(folder / "studio.json")
    data = read(folder / "analysis.json")
    manifest = read(folder / "manifest.json")
    assert set(manifest) == {*ARTIFACTS, "analysis.json", "studio.json"}
    for name, checksum in manifest.items():
        assert sha256(folder / name) == checksum, name
    assert meta["downloads"] == {n: manifest[n] for n in ARTIFACTS}
    assert data["policies"][data["selected"]] == load_policy(folder / "policy.json")
    usage = data["usage"]
    comparison = rows(folder / "comparisons.csv")
    reviews = rows(folder / "review.csv")
    tools = rows(folder / "tool_calls.csv")
    tests = index_many(reviews)
    calls = index_many(tools)
    assert len(comparison) == usage["evaluation"]
    assert len(reviews) == usage["review_pairs"]
    assert len(tools) == usage["tools"]
    completed = {r["key"]: r for r in comparison if r["status"] == "completed"}
    assert len({r["key"] for r in comparison}) == len(comparison)
    assert set(tests) == set(completed)
    for key, r in completed.items():
        assert r["policy"] == data["policies"][r["arm"]]["sha256"]
        assert int(r["calls"]) == len(calls[key])
        confirm_pairs(r, tests[key], data["protocol"]["threshold"])
    for scope, results in data["summary"].items():
        for arm, v in results.items():
            sample = [r for r in comparison if r["scope"] == scope and r["arm"] == arm]
            assert len(sample) == v["tasks"]
            assert sum(x["passed"] == "True" for x in sample) == v["passed"]
            assert sum(x["search_pass"] == "True" for x in sample) == v["search_pass"]
    seen = set()
    for pose in Chem.SDMolSupplier(str(folder / "submitted.sdf")):
        assert pose is not None and pose.GetConformer().Is3D()
        key = pose.GetProp("_Name")
        assert key not in seen and key in completed
        seen.add(key)
        row = completed[key]
        assert Chem.MolToSmiles(pose) == row["selected_smiles"]
        for field in (
            "policy",
            "scope",
            "arm",
            "selected",
            "selected_smiles",
            "tool_sha256",
            "passed",
            "worst",
            "search_delta",
        ):
            assert pose.GetProp(field) == row[field]
    assert seen == set(completed)
    with zipfile.ZipFile(folder / "traces.zip") as bundle:
        assert bundle.testzip() is None
        names = bundle.namelist()
        assert len(set(names)) == len(names)
        assert all(
            not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts for n in names
        )
        assert bundle.read("analysis.json") == (folder / "analysis.json").read_bytes()
        for name in BINDINGS:
            assert (
                hashlib.sha256(bundle.read("rolling/" + name)).hexdigest() == meta["bindings"][name]
            )
        ordered = [
            n.split("/")[1] for n in names if n.startswith("runs/") and n.endswith("/seal.json")
        ]
        assert len(ordered) == usage["runs"] and set(calls) <= set(ordered)
        total = 0
        for key in ordered:
            base = "runs/" + key + "/"
            seal = json.loads(bundle.read(base + "seal.json"))
            record = seal["row"]
            assert digest([record, seal["files"]]) == seal["sha256"]
            assert len(calls[key]) == record["calls"]
            for k in (
                "summary.json",
                "decisions.jsonl",
                "trajectory.jsonl",
                "worker_calls.json",
                "protocol.json",
                "tool_calls.jsonl",
                "review/review.json",
                *(f"review/trial_{n}/review.json" for n in range(1, 4)),
            ):
                if k in seal["files"]:
                    assert hashlib.sha256(bundle.read(base + k)).hexdigest() == seal["files"][k]
            if not record["calls"]:
                assert record["status"] != "completed"
                continue
            raw = bundle.read(base + "tool_calls.jsonl")
            actions = list(map(json.loads, raw.splitlines()))
            for i, (original, csv_row) in enumerate(zip(actions, calls[key], strict=True), 1):
                assert int(csv_row["index"]) == i == original["index"]
                assert original["tool"] == csv_row["tool"]
                assert digest(original["arguments"]) == csv_row["arguments_sha256"]
                assert digest(original["result"]) == csv_row["result_sha256"]
            if record["status"] == "completed":
                assert hashlib.sha256(raw).hexdigest() == record["tool_sha256"]
                assert all(r["tool_sha256"] == record["tool_sha256"] for r in calls[key])
                assert actions[-1]["tool"] == "submit_candidate"
                assert actions[-1]["arguments"]["candidate_id"] == record["selected"]
                assert sum(c["tool"] == "submit_candidate" for c in actions) == 1
                if key in completed:
                    assert completed[key]["selected"] == record["selected"]
                    assert completed[key]["tool_sha256"] == record["tool_sha256"]
                    assert completed[key]["selected_smiles"] == record["selected_smiles"]
                    assert list(map(lambda r: float(r["delta"]), tests[key])) == record["trials"]
            total += len(actions)
        assert total == usage["tools"]
        for row in data.get("wide", []):
            base = "wide/" + row["arm"] + "/"
            sealed = json.loads(bundle.read(base + "seal.json"))
            assert sealed["row"] == row
            assert (
                hashlib.sha256(bundle.read(base + "run/tool_calls.jsonl")).hexdigest()
                == row["tool_sha256"]
            )
        for arm, row in zip(data["arms"], data["abl1"], strict=True):
            initial = json.loads(bundle.read(f"abl1/{arm}/candidates/c0000/request.json"))
            assert initial["smiles"] == data["abl1_start"]
            assert (
                hashlib.sha256(bundle.read("abl1/" + arm + "/tool_calls.jsonl")).hexdigest()
                == row["tool_sha256"]
            )
        if "pool" in data:
            pool = data["pool"]
            assert json.loads(bundle.read("pool/locked.json"))["selected"] == pool["selected"]
            assert hashlib.sha256(bundle.read("pool/locked.json")).hexdigest() == pool["locked"]
            assert len(json.loads(bundle.read("pool/workers.json"))) == pool["calls"]
            listing = list(csv.DictReader(io.StringIO(bundle.read("pool/pool.csv").decode())))
            assert len(listing) == pool["tested"] + 1
            assert [r["smiles"] for r in listing if r["selected"] == "True"] == [pool["smiles"]]
            if near := pool.get("nearest"):
                assert pool["selected"] == "c0000" and pool["both"] == 0
                pairs = [r for r in listing if r["id"] != "c0000" and r["primary"] and r["second"]]
                best = max(
                    pairs,
                    key=lambda r: (
                        min(float(r["primary"]), float(r["second"])),
                        float(r["primary"]),
                        r["id"],
                    ),
                )
                assert near == dict(
                    id=best["id"],
                    smiles=best["smiles"],
                    primary=float(best["primary"]),
                    second=float(best["second"]),
                )
                assert min(near["primary"], near["second"]) < data["protocol"]["threshold"]
            poses = Chem.ForwardSDMolSupplier(io.BytesIO(bundle.read("pool/locked.sdf")))
            assert [Chem.MolToSmiles(m) for m in poses] == list(
                dict.fromkeys([pool["baseline_smiles"], pool["smiles"]])
            )
    groups = (len(data["arms"]) + 4) // 6
    sections = ["RESULTS", "LEARNING", "TARGETS", "EXAMPLE"] * groups + (
        ["ROUNDS"] if "wide" in data else []
    )
    if "pool" in data:
        sections.append("POOL")
    pages = (
        subprocess.check_output(
            ["pdftotext", "-layout", str(folder / "report.pdf"), "-"], text=True
        )
        .strip()
        .split("\f")
    )
    for text, heading in zip(pages, sections, strict=True):
        assert heading in text and "LIGOPT" in text and len(text) > 400
    print("FILES", len(comparison), "evaluations", total, "calls", len(pages), "pages", flush=True)
    return data, comparison


def download(page, selector):
    with page.expect_download(timeout=15000) as result:
        page.locator(selector).click()
    return result.value.path().read_bytes()


def widths(page, out, prefix):
    for width in (320, 390, 768, 1300):
        page.set_viewport_size({"width": width, "height": 920})
        page.evaluate("document.fonts.ready")
        page.evaluate("Promise.all(Array.from(document.images,x=>x.decode()))")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (prefix, width)
        if width in (390, 1300) and out:
            page.screenshot(path=out / f"{prefix}-{width}.png", full_page=True)


def offline(browser, folder, data, comparison, out):
    page = browser.new_page(offline=True, accept_downloads=True, locale="zh-CN")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None,
    )
    page.goto((folder / "index.html").as_uri())
    page.wait_for_selector("#cases tr")
    page.locator("#trail summary").click()
    widths(page, out, "offline")
    page.locator("#trail summary").click()
    checks = 0
    for scope in ("validation", "stress", "reserved"):
        page.click(f'#scope [data-scope="{scope}"]')
        for arm in data["arms"]:
            page.click(f'#table [data-arm="{arm}"] button')
            assert page.input_value("#arm") == arm
            items = [r for r in comparison if r["scope"] == scope and r["arm"] == arm]
            assert len(items) == page.locator("#cases tr").count()
            for value, condition in [
                ("pass", lambda r: r["passed"] == "True"),
                ("lost", lambda r: r["search_pass"] == "True" and r["passed"] != "True"),
                ("base", lambda r: r["baseline_returned"] == "True"),
            ]:
                page.select_option("#outcome", value)
                assert page.locator("#cases tr").count() == sum(condition(r) for r in items)
            page.select_option("#outcome", "all")
            checks += 1
    page.select_option("#arm", data["selected"])
    page.fill("#lookup", "no_such_molecule")
    assert page.locator("#save").is_disabled() and page.locator("#reset").is_visible()
    page.click("#reset")
    page.locator("#targets [data-t]").first.click()
    assert page.locator("#targets [aria-pressed=true]").count() == 1
    page.locator("#targets [aria-pressed=true]").click()
    example = next(
        r
        for r in comparison
        if r["scope"] == "reserved" and r["arm"] == data["selected"] and r["status"] == "completed"
    )
    page.fill("#lookup", example["task_id"])
    page.click(f'#cases [data-key="{example["task_id"]}"] button')
    page.locator("#trail summary").click()
    assert page.locator("#trail .tool").count() == int(example["calls"])
    assert page.locator("#trail code").inner_text() == example["tool_sha256"]
    csv_rows = list(csv.DictReader(io.StringIO(download(page, "#save").decode())))
    assert example["task_id"] in [r["task_id"] for r in csv_rows]
    (mol,) = Chem.ForwardSDMolSupplier(io.BytesIO(download(page, "#sdf")))
    assert (
        mol.GetProp("_Name") == example["key"]
        and Chem.MolToSmiles(mol) == example["selected_smiles"]
    )
    for arm in data["arms"]:
        page.select_option("#weights", arm)
        raw = download(page, "#policy")
        assert validate_policy(json.loads(raw)) == data["policies"][arm]
        if arm == data["selected"]:
            assert raw == (folder / "policy.json").read_bytes()
    if "wide" in data:
        for row in data["wide"]:
            page.click(f'[data-wide="{row["arm"]}"]')
            assert row["tool_sha256"] in page.locator("#wide-detail").inner_text()
            assert page.locator("#wide-detail tbody tr").count() == len(
                data["finalists"][row["arm"]]
            )
        with zipfile.ZipFile(folder / "traces.zip") as archive:
            for ext in ("csv", "sdf"):
                assert download(page, "#wide-" + ext) == archive.read("wide/wide." + ext)
    if "pool" in data:
        if near := data["pool"].get("nearest"):
            assert near["id"] in page.locator("#pool").inner_text()
            assert "未达标" in page.locator("#pool").inner_text()
        with zipfile.ZipFile(folder / "traces.zip") as archive:
            for ext, name in (("csv", "pool.csv"), ("sdf", "locked.sdf")):
                assert download(page, "#pool-" + ext) == archive.read("pool/" + name)
        assert page.locator("#pool tbody tr").count() == len(data["pool"]["stages"])
    widths(page, None, "expanded")
    assert not errors, errors
    page.close()
    return dict(
        filters=checks,
        policy_downloads=len(data["arms"]),
        wide_arms=len(data.get("wide", [])),
        errors=errors,
    )


def local_portal(browser, url):
    if (
        urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}
        or urlsplit(url).scheme != "http"
    ):
        raise ValueError("Only loopback Studio URLs are supported")
    page = browser.new_page(accept_downloads=True, locale="zh-CN")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def gate(route):
        req = route.request
        if req.method == "GET" and req.url.startswith(url):
            route.continue_()
        else:
            errors.append(req.method + " " + req.url)
            route.abort()

    page.route("**/*", gate)
    return page, errors


def portal(browser, folder, url, out, *, stream=False):
    page, errors = local_portal(browser, url)
    if stream:
        inputs = [sha256(folder.parent / "run/results.json"), sha256(folder / "manifest.json")]
        files = [n for n in read(folder / "manifest.json") if n != "analysis.json"]
    else:
        meta = read(folder / "studio.json")
        inputs = [meta["bindings"][n] for n in ("selection.json", "reserved.json")]
        files = ARTIFACTS
    key = hashlib.sha256("|".join([folder.parent.name, *inputs]).encode()).hexdigest()[:32]
    page.goto(url + "#harness")
    links = f'#harness-rsi a[href*="/rsi/{key}/"]'
    page.wait_for_selector(links)
    assert page.locator(links).count() == len(files)
    if stream:
        box = page.locator(f'#harness-rsi [data-stream="{key}"]')
        assert box.locator('[download="policy.json"]').count() == 0
        analysis = read(folder / "analysis.json")
        mode = "all" if analysis["protocol"]["format"] == "ligopt-unseen-1" else "primary"
        expected = analysis["comparisons"][mode]["scores"]
        for k in ("cold", "first", "fixed", "rolling"):
            assert box.locator(f'[data-arm="{k}"] strong').inner_text() == (
                f"{expected[k]['passed']}/{expected[k]['tasks']}"
            )
    widths(page, out, "portal")
    for name in files:
        assert download(page, links + f'[download="{name}"]') == (folder / name).read_bytes()
    assert not errors, errors
    page.close()
    return dict(id=key, downloads=list(files), errors=errors)


def check(folder, url=None, out=None, only_portal=False):
    if out:
        out.mkdir(parents=True, exist_ok=False)
    proof = dict(manifest=sha256(folder / "manifest.json"))
    if not only_portal:
        data, comparison = check_files(folder)
        proof["usage"] = data["usage"]
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        try:
            if not only_portal:
                proof["offline"] = offline(browser, folder, data, comparison, out)
            if url:
                proof["portal"] = portal(browser, folder, url.rstrip("/") + "/", out)
        finally:
            browser.close()
    if out:
        write_json(out / "verification.json", proof)
    print(json.dumps(proof, ensure_ascii=False), flush=True)
    print("VERIFIED", folder, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--url")
    p.add_argument("--output", type=Path)
    p.add_argument("--only-portal", action="store_true")
    args = p.parse_args()
    if args.only_portal and not args.url:
        p.error("--only-portal requires --url")
    check(args.folder.resolve(), args.url, args.output, args.only_portal)
