"""Check lineage report exports and exercise every arm and decision without network access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from build_rsi_lineage_report import ATTACHMENTS
from learn_rsi_lineages import ARMS, PARENTS, REVIEW, STAGES, WAVES, WIDTH
from rdkit import Chem

from ligand_opt.glue_print import launch_chromium
from ligand_opt.rsi_study import read
from ligand_opt.utils import sha256, write_json


def check_files(root):
    manifest = read(root / "manifest.json")
    assert set(manifest) == {
        *ATTACHMENTS,
        "index.html",
        "poses/index.html",
        "poses/analysis.json",
        "poses/poses.sdf",
        "poses/poses.csv",
        "poses/manifest.json",
    }
    for name, expected in manifest.items():
        assert not (root / name).is_symlink() and sha256(root / name) == expected
    data = read(root / "analysis.json")
    assert data["format"] == "abl1-lineage-report-1" and data["api_requests"] == 0
    assert data["arms"] == list(ARMS) and len(data["waves"]) == WAVES * len(ARMS)
    actions = data["rows"]
    keys = {(r["arm"], r["wave"], r["cid"]): r for r in actions}
    assert len(keys) == len(actions) == WIDTH * PARENTS * WAVES * len(ARMS)
    with (root / "proposals.csv").open(newline="") as stream:
        proposals = list(csv.DictReader(stream))
    assert len(proposals) == len(keys)
    for row in proposals:
        r = keys[row["arm"], int(row["wave"]), row["cid"]]
        assert (row["parent_id"], row["smiles"], int(row["atom"]), row["fragment"]) == (
            r["parent_id"],
            r["smiles"],
            r["edit"]["atom_index"],
            r["edit"]["fragment_smiles"],
        )
        assert [float(row[k]) for k in ("primary", "second")] == r["gains"]
        assert (row["dual"] == "True") == r["dual"] == (min(r["gains"]) >= 0.5)
        assert (row["locked"] == "True") == (r["cid"] == data["summary"][row["arm"]]["selected"])
    assert len({r["smiles"] for r in actions}) == len({r["cid"] for r in actions}) == data["unique"]
    summaries = read(root / "poses/analysis.json")
    members = {r["cid"]: r["smiles"] for r in summaries["rows"]}
    assert (
        len(members) == data["unique"] + 1
        and data["dual"] == summaries["totals"]["all"]["both_pass"]
    )
    children = list(Chem.SDMolSupplier(str(root / "children.sdf")))
    assert (
        len(children) == len(members)
        and {m.GetProp("id"): Chem.MolToSmiles(m) for m in children} == members
    )
    with (root / "measurements.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    records = {r["key"]: r for r in data["measures"]}
    assert len(table) == len(records) == len(data["measures"])
    assert {r["key"] for r in table} == records.keys()
    for row in table:
        item = records[row["key"]]
        for k, v in item.items():
            assert row[k] == ("" if v is None else str(v)), (k, row["key"])
        if item["status"] == "ok":
            assert item["gain"] == item["baseline"] - item["score"]
    poses = list(Chem.SDMolSupplier(str(root / "all_poses.sdf")))
    ok = [r for r in data["measures"] if r["status"] == "ok"]
    assert len(poses) == data["poses"] == len(ok)
    for m, r in zip(poses, ok, strict=True):
        assert m.GetConformer().Is3D() and Chem.MolToSmiles(m) == members[r["cid"]]
        for field in ("cid", "stage", "pose_sha256", "result_sha256"):
            assert m.GetProp(field) == r[field]
        assert [m.GetIntProp(k) for k in ("seed", "exhaustiveness")] == list(STAGES[r["stage"]])
        assert m.GetIntProp("vina_seed") == r["vina_seed"]
        assert abs(m.GetDoubleProp("core_rmsd_A") - r["core_rmsd_A"]) < 1e-9
        assert abs(m.GetDoubleProp("gain_kcal_mol") - r["gain"]) < 1e-9
    with zipfile.ZipFile(root / "traces.zip") as archive:
        assert archive.testzip() is None and len(set(archive.namelist())) == len(archive.namelist())

        def check(name, signature):
            blob = archive.read(name)
            assert hashlib.sha256(blob).hexdigest() == signature
            return json.loads(blob)

        lock = check("lock.json", data["lock"])
        assert lock["protocol"] == data["study"]
        check("protocol.json", data["study"])
        summary = check("results.json", data["source"])
        workers = check("workers.json", summary["workers"])
        assert {w["key"] for w in workers} == records.keys()
        for name, h in lock["inputs"].items():
            check(name, h)
        for a in data["arms"]:
            choice = data["summary"][a]
            who = choice["selected"]
            assert who == lock[a]["selected"] == summary["summary"][a]["selected"]
            if who == "c0000":
                assert not choice["confirmed"] and not choice["confirmation_gains"]
                continue
            review = {
                x["stage"]: x["gain"]
                for x in data["measures"]
                if x["cid"] == who and x["stage"] in REVIEW
            }
            assert set(review) == set(REVIEW)
            assert [review[k] for k in REVIEW] == choice["confirmation_gains"]
            assert choice["confirmed"] == all(x is not None and x >= 0.5 for x in review.values())
    pdf = subprocess.check_output(["pdftotext", "-layout", root / "report.pdf", "-"], text=True)
    pages = pdf.strip().split("\f")
    assert len(pages) == 2 and all("LIGOPT" in p and len(p) > 400 for p in pages)
    assert not any(k in pdf for k in ("undefined", "null", "NaN", "[object Object]"))
    assert str(data["unique"]) in pages[0] and "SHA-256" in pages[1]
    return data


def browser_check(root, data, out):
    from playwright.sync_api import sync_playwright

    widths = [320, 390, 768, 1360]
    errors = []
    n = 0
    with sync_playwright() as pw:
        b = launch_chromium(pw)
        try:
            p = b.new_page(offline=True, locale="zh-CN", accept_downloads=True)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "request",
                lambda r: errors.append(r.url) if r.url.startswith(("https:", "http:")) else None,
            )
            p.goto((root / "index.html").as_uri())
            assert p.locator("#comparison tbody tr").count() == len(ARMS)
            assert p.locator("#waves tbody td").count() == len(ARMS) * (WAVES + 2)
            for w in widths:
                p.set_viewport_size(dict(width=w, height=896))
                p.evaluate("document.fonts.ready")
                p.evaluate("Promise.all([...document.images].map(i=>i.decode()))")
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
                if w in (390, 1360):
                    p.screenshot(path=out / f"report-{w}.png", full_page=True)
            for arm in ARMS:
                p.select_option("#wave", "all")
                p.select_option("#arm", arm)
                who = data["summary"][arm]["selected"]
                if who != "c0000":
                    p.click("#go")
                    assert p.locator("#choice").input_value() == who
                    assert p.locator("#measures tbody tr").count() == len(STAGES)
                else:
                    assert p.locator("#go").is_disabled()
                for wave in range(1, WAVES + 1):
                    p.select_option("#wave", str(wave))
                    wanted = [r for r in data["rows"] if r["wave"] == wave and r["arm"] == arm]
                    assert len(wanted) == p.locator("#all tbody tr").count() == PARENTS * WIDTH
                    current = p.locator("#choice").input_value()
                    p.click("#next")
                    assert p.locator("#choice").input_value() != current
                    actual = p.evaluate("""async()=>{
                        const ids=[],e=document.getElementById('choice');
                        for(const option of [...e.options]){
                            e.value=option.value;
                            e.dispatchEvent(new Event('change'));
                            await Promise.all([...document.images].map(i=>i.decode()));
                            ids.push([e.value,document.getElementById("smiles").textContent,
                                document.getElementById("pose").getAttribute("href"),
                                document.querySelector("#chain").textContent,document.images.length]);
                        }
                        return ids;
                    }""")
                    expected = {r["cid"]: r for r in wanted}
                    assert set(expected) == {s[0] for s in actual}
                    for cid, smi, url, chain, images in actual:
                        row = expected[cid]
                        assert smi == row["smiles"] and url == "poses/index.html#" + cid
                        assert images == 2 and row["parent_id"] in chain
                        n += 1
                p.locator("#all button").first.click()
                assert (
                    p.locator("#all button").first.inner_text()
                    == p.locator("#choice").input_value()
                )
            for name in ATTACHMENTS:
                with p.expect_download(timeout=12000) as event:
                    p.locator(f'a[download="{name}"]').click()
                assert event.value.suggested_filename == name
                assert sha256(event.value.path()) == sha256(root / name)
            selected = p.locator("#choice").input_value()
            p.click("#pose")
            p.wait_for_selector("#choose")
            assert p.locator("#choose").input_value() == selected and not errors, errors
        finally:
            b.close()
    proof = dict(
        manifest=sha256(root / "manifest.json"),
        widths=widths,
        assignments=n,
        unique=data["unique"],
        downloads=list(ATTACHMENTS),
        poses=data["poses"],
        workers=len(data["measures"]),
        pages=2,
        errors=errors,
    )
    write_json(out / "verified.json", proof)
    return proof


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions for the offline checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.report.resolve()
    print(json.dumps(browser_check(directory, check_files(directory), args.output)))
