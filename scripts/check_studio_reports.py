"""Replay completed Studio jobs in a browser. Never submit a model or design request."""

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import requests
from playwright.sync_api import sync_playwright

from ligand_opt.activity import verify, visible_fields
from ligand_opt.glue import CONTROLS
from ligand_opt.glue_print import launch_chromium
from ligand_opt.harness_history import REPORT_FILES
from ligand_opt.openai_api import IDENTITY
from ligand_opt.utils import sha256, write_json


def read(path):
    return json.loads(path.read_text())


def fetch(url):
    response = requests.get(url, timeout=15, allow_redirects=False)
    assert response.status_code == 200, (url, response.status_code)
    return response


def widths(page, output, name):
    for width in (320, 390, 768, 1300):
        page.set_viewport_size({"width": width, "height": 960})
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(120)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (name, width)
        if output and width in (390, 1300):
            page.screenshot(path=output / f"{name}-{width}.png", full_page=True)


def downloads(page, area, base, folder, expected):
    links = page.locator(area + " a[download]")
    names = [link.get_attribute("download") for link in links.all()]
    assert sorted(names) == sorted(expected), (names, expected)
    for link, name in zip(links.all(), names, strict=True):
        assert link.evaluate("a=>a.href") == base + "/" + name
        assert fetch(base + "/" + name).content == (folder / name).read_bytes(), name
        if name.endswith((".html", ".pdf")):
            with page.expect_download() as downloaded:
                link.click()
            assert sha256(downloaded.value.path()) == sha256(folder / name)
    return len(names)


def harness(page, url, folder, output):
    root = url + "api/research/harness"
    summary = read(folder / "summary.json")
    started = read(folder / "protocol.json")["started_at"]
    (item,) = [r for r in fetch(root).json() if r["started"] == started]
    key = item["id"]
    base = root + "/" + key
    trace = fetch(base).json()
    assert trace["count_matches"] and trace["status"] == "completed"
    expected = list(REPORT_FILES)
    if summary["method"] == "rsi":
        policy = read(folder / "edit_policy.json")
        assert trace["method"] == "rsi" and trace["authentication"] is None
        assert trace["policy_sha256"] == policy["sha256"] and trace["model"].startswith("RSI")
        assert (
            trace["observations"] == policy["observations"] and not summary["api_usage"]["requests"]
        )
        expected.extend(["review_trials.csv", "edit_policy.json"])
    else:
        assert trace["model"] == IDENTITY["model"] and trace["authentication"] == "api_key"
        if (folder / "edit_policy.json").exists():
            assert read(folder / "report/audit.json")["advice"]["batches"] > 0
            expected.extend(["advice.csv", "edit_policy.json"])
    assert trace["count"] == summary["tool_calls"]
    assert trace["has_report"] and trace["downloads"] == expected
    assert requests.get(base + "/manifest.json", timeout=5).status_code == 404
    page.goto(url + "#harness/" + key)
    page.wait_for_selector("#harness-info a[download]")
    assert page.locator("[data-call]").count() == trace["count"]
    edit = next(c for c in trace["calls"] if c["tool"] == "edit_ligand")
    assert "rationale" not in json.dumps(edit["input"])
    page.locator(f'[data-call="{edit["index"]}"]').click()
    assert "atom_index" in page.inner_text("#inspect-event")
    page.locator("[data-call]").last.click()
    assert "submit_candidate" in page.inner_text("#inspect-event")
    assert summary["selected_candidate_id"] in page.inner_text("#inspect-event")
    count = downloads(page, "#harness-info", base, folder / "report", expected)
    if summary["method"] == "rsi":
        assert "API Key" not in page.inner_text("#harness-info")
        assert str(policy["tasks"]) in page.inner_text("#harness-info")
    widths(page, output, "harness")
    with page.expect_download() as saved:
        page.click("#save-trace")
    assert read(saved.value.path())["trace"] == trace
    page.set_input_files("#read-trace", saved.value.path())
    page.wait_for_selector("#save-trace", state="hidden")
    assert page.locator("#harness-info a[download]").count() == 0
    page.goto(url + "?check=import")
    page.locator('[data-act="import"]').first.click()
    page.set_input_files("#json", folder / "report/report.json")
    page.wait_for_selector(".score .metrics")
    report = read(folder / "report/report.json")
    entries = page.locator(".metrics .metric strong").all_text_contents()
    for value, kind in zip(entries, ["search", "review"], strict=True):
        row = report[kind]
        assert float(value.replace("−", "-")) == round(row["baseline"] - row["selected"], 3)
    passed = report["search"]["passed"] and report["review"]["passed"]
    assert page.locator(".score .result.pass").count() == int(passed)
    widths(page, output, "import")
    return dict(id=key, calls=trace["count"], downloads=count, displayed=entries)


def follow(url, folder):
    """Wait for an existing job over SSE without keeping a browser or a POST alive."""
    key = folder.name.removeprefix("glue_")
    assert re.fullmatch("[0-9a-f]{32}", key)
    base = url + "api/research/" + key
    archive = fetch(base + "/export").json()
    current = archive["run"]
    assert verify(archive["events"]) == current["last_hash"]
    if current["status"] == "running":
        print(f"Following {key} from event {current['last_seq']}", flush=True)
        with requests.get(
            base + "/events",
            params={"after": current["last_seq"]},
            stream=True,
            timeout=(5, 40),
            allow_redirects=False,
        ) as stream:
            assert stream.status_code == 200
            for line in stream.iter_lines(chunk_size=1):
                if line == b"event: end":
                    break
                if line.startswith(b"data: "):
                    item = json.loads(line[6:])
                    print(item["time"], item["event"], item["stage"], flush=True)
                    if item["status"] != "running":
                        break
        current = fetch(base + "/export").json()["run"]
    if current["status"] != "completed":
        raise RuntimeError(f"Job {key} status is {current['status']}. Recheck this same ID.")


def glue(page, url, folder, output):
    key = folder.name.removeprefix("glue_")
    assert re.fullmatch("[0-9a-f]{32}", key)
    base = url + "api/research/" + key
    archive = fetch(base + "/export").json()
    events, run = archive["events"], archive["run"]
    assert run["status"] == "completed" and verify(events) == run["last_hash"]
    assert len(events) == run["last_seq"] and not archive["training_approved"]
    result = read(folder / "results.json")
    assert events[-1]["event"] == "task.completed" and events[-1]["data"] == result
    origin = read(folder / "panel_source.json")
    source = Path(origin["path"])
    for name in ("protocol.json", "summary.json", "tool_calls.jsonl"):
        assert sha256(source / name) == origin["sha256"][name]
    calls = list(map(json.loads, (source / "tool_calls.jsonl").read_text().splitlines()))
    started = [e for e in events if e["event"] == "tool.started"]
    finished = [e for e in events if e["event"] == "tool.completed"]
    harness_id = events[0]["data"].get("harness_id")
    if harness_id:
        assert not started and not finished and not events[0]["data"]["requested_model"]
        assert all(e["actor"] != "model" for e in events)
        trace = fetch(url + "api/research/harness/" + harness_id).json()
        assert trace["count_matches"] and trace["glue_panel"]
        assert trace["started"] == read(source / "protocol.json")["started_at"]
        assert [c["tool"] for c in trace["calls"]] == [c["tool"] for c in calls]
    for call, start, end in zip([] if harness_id else calls, started, finished, strict=True):
        assert start["seq"] == end["parent"] and start["seq"] < end["seq"]
        assert start["data"]["tool"] == end["data"]["tool"] == call["tool"]
        assert start["data"]["input"] == visible_fields(call["arguments"])
        assert end["data"]["observation"] == visible_fields(call["result"])
    if output:
        write_json(output / "glue-events.json", archive)
    page.goto(url + "#research/" + key)
    page.wait_for_selector("#review-outcome details")
    panel = page.locator("#review-outcome")
    assert panel.locator("details").count() == len(result["candidates"])
    missing = [n for n in CONTROLS if not any(c["name"] == n for c in result["candidates"])]
    assert all(n in panel.inner_text() for n in missing)
    expected = [
        "report.html",
        "CRBN_YY1.pdf",
        "comparison.csv",
        "results.json",
        "candidates.csv",
        "candidates.sdf",
    ]
    if result["passed"]:
        expected.append("shortlist.sdf")
    for row in result["candidates"]:
        if row["valid_poses"]:
            expected.extend(row["candidate_id"] + suffix for suffix in [".sdf", ".cif"])
    count = downloads(page, "#review-outcome", base, folder, expected)
    page.reload()
    page.wait_for_selector("#review-outcome details")
    panel.locator("details summary").first.click()
    assert panel.locator("details[open] code").is_visible()
    widths(page, output, "glue")
    if harness_id:
        panel.locator(f'a[href="#harness/{harness_id}"]').click()
        page.wait_for_selector("#panel-plan")
        assert page.locator("[data-call]").count() == len(calls)
        # An integrity error must keep the user on the saved panel. Retrying must
        # be another read-only check instead of a new calculation request.
        endpoint = url + "api/research/harness/" + harness_id + "/panel-plan"
        page.route(
            endpoint,
            lambda route: route.fulfill(status=409, json={"error": "integrity"}),
            times=1,
        )
        page.click("#panel-plan")
        page.wait_for_function(
            """() => /未通过校验|could not be verified/.test(
                document.querySelector('#harness-info [role=status]').textContent
            ) && !document.querySelector('#panel-plan').disabled"""
        )
        assert page.url.endswith("#harness/" + harness_id)
        page.click("#panel-plan")
        page.wait_for_url("**/#research/" + key)
        page.wait_for_selector("#review-outcome details")
    return dict(
        id=key,
        calls=len(calls),
        reused_panel=harness_id,
        integrity_retry_checked=bool(harness_id),
        events=len(events),
        downloads=count,
        last_hash=run["last_hash"],
        missing_controls=missing,
    )


def check(url, abl1=None, panel=None, output=None, wait=False):
    url = url.rstrip("/") + "/"
    assert re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):[0-9]+/", url)
    if output:
        output.mkdir(parents=True, exist_ok=True)
    identity = fetch(url + "api/research").json()["harness"]
    assert identity["provider"] == "openai" and identity["model"] == IDENTITY["model"]
    assert identity["authentication"] == ["api_key"]
    if panel and wait:
        follow(url, panel)
    records = {}
    with sync_playwright() as pw:
        browser = launch_chromium(pw)
        page = browser.new_page(locale="zh-CN", accept_downloads=True)
        errors = []
        page.set_default_timeout(14000)
        page.on("pageerror", lambda e: errors.append(str(e)))

        def read_only(route):
            req = route.request
            if req.method == "GET" and req.url.startswith(url):
                route.continue_()
            else:
                errors.append((req.method, urlsplit(req.url).hostname))
                route.abort()

        page.route("**/*", read_only)
        if abl1:
            records["abl1"] = harness(page, url, abl1, output)
        if panel:
            records["glue"] = glue(page, url, panel, output)
        assert not errors, errors
        browser.close()
    if output:
        write_json(output / "studio-checks.json", records)
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--abl1", type=Path)
    parser.add_argument("--glue", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wait", action="store_true", help="Follow an existing glue job over SSE")
    args = parser.parse_args()
    if not (args.abl1 or args.glue):
        parser.error("Provide at least one completed run")
    check(args.url, args.abl1, args.glue, args.output, args.wait)
