"""Local paired feedback. The browser only selects opaque run and plan IDs."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from . import experimental, glue_feedback
from .design import Followup
from .models import load_task
from .report import build_report
from .utils import sha256, write_json

KEY = r"[a-f0-9]{32}"
ROUTE = re.compile(rf"/api/experiments(?:/({KEY})(?:/({KEY})/measurements\.csv)?)?")
MB = 1024 * 1024
MAX_BODY = 17 * MB


def _read(path):
    if path.is_symlink() or path.stat().st_size > 2 * MB:
        raise ValueError("Invalid metadata")
    return json.loads(path.read_text())


def _decode(data, limit):
    if not isinstance(data, str):
        raise ValueError("Invalid upload")
    raw = base64.b64decode(data, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("Invalid upload size")
    return raw


def _record(run):
    protocol = _read(run / "protocol.json")
    summary = _read(run / "summary.json")
    task = protocol["task"]
    if (
        summary["status"] != "completed"
        or summary["task_id"] != task["task_id"]
        or "tool_calls_by_name" not in summary
    ):
        raise ValueError("Unfinished run")
    started = datetime.fromisoformat(protocol["started_at"]).isoformat()
    # Use the same keys as the existing Studio and Protein Harness views.
    match = re.fullmatch("studio_(" + KEY + ")", run.parent.name) if run.name == "run" else None
    key = match[1] if match else hashlib.sha256(f"{run}\0{started}".encode()).hexdigest()[:32]
    return dict(
        id=key,
        started=started,
        target=task["target"]["name"],
        method=protocol["method"],
        candidate=summary["selected_candidate_id"],
        simulated="SIMULATED_FEEDBACK" in task.get("provenance", ""),
    )


def catalog(roots):
    records = {}
    for root in roots:
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            run = folder / "run" if (folder / "design.json").is_file() else folder
            if run.is_symlink() or not (run / "candidates.csv").is_file():
                continue
            try:
                record = _record(run)
                records[record["id"]] = (run, record)
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return records


def _directory(folder, key):
    if not isinstance(key, str) or not re.fullmatch(KEY, key):
        raise ValueError("Unknown ID")
    child = folder / key
    if child.is_symlink():
        raise ValueError("Invalid directory")
    return child


def _plan(folder, run):
    data = _read(folder / "plan.json")
    if data["run"] != str(run.resolve()):
        raise ValueError("Plan belongs to another run")
    ternary = data["format"] == "ligopt-ternary-1"
    files = glue_feedback.FILES if ternary else experimental.FILES
    if any(sha256(run / name) != data["hashes"][name] for name in files):
        raise ValueError("Archive changed")
    return data


def _result(folder):
    """Verify the measurements, source and proposed task before displaying or running them."""
    review = folder / "review"
    report = _read(review / "report.json")
    raw = (review / "measurements.csv").read_bytes()
    check, task = experimental.decision(folder, raw, folder / "source.bin")
    if any(report.get(k) != v for k, v in check.items()):
        raise ValueError("Feedback record changed")
    if task is not None:
        path = review / "next_task.yaml"
        if sha256(path) != report["next_task_sha256"] or task != load_task(path):
            raise ValueError("Next task changed")
    return report, task


def _public(folder, run):
    plan = _plan(folder, run)
    if plan.get("previous"):
        parent = _directory(folder.parent, plan["previous"]["id"])
        if sha256(parent / "review/report.json") != plan["previous"]["report"]:
            raise ValueError("Previous assay changed")
        _plan(parent, run)
        prior, _ = _result(parent)
        if plan["candidate"] != prior["next_candidate"] or any(
            plan[k] != prior["plan"][k] for k in glue_feedback.SETTINGS if k != "candidate"
        ):
            raise ValueError("Follow-up settings changed")
    info = {k: v for k, v in plan.items() if k != "run"}
    info.update(
        id=folder.name, plan_sha256=sha256(folder / "plan.json"), status="awaiting_measurements"
    )
    if (folder / "review").exists():
        report, _ = _result(folder)
        info.update({k: v for k, v in report.items() if k not in {"plan", "source"}})
        info["report_sha256"] = sha256(folder / "review/report.json")
    if (folder / "next.json").is_file():
        child = _read(folder / "next.json")["id"]
        if not re.fullmatch(KEY, child):
            raise ValueError("Invalid next ID")
        info["next"] = child
    return info


def _review(folder, data):
    raw = _decode(data["csv"], 2 * MB)
    source = _decode(data["source"], 10 * MB)
    # Publish only a complete review. Failed validation leaves the blank plan reusable.
    with TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        (tmp / "input.csv").write_bytes(raw)
        (tmp / "source.bin").write_bytes(source)
        report = experimental.review(folder, tmp / "input.csv", tmp / "source.bin", tmp / "review")
        report["source"] = str(folder / "source.bin")
        write_json(tmp / "review/report.json", report)
        (tmp / "source.bin").rename(folder / "source.bin")
        (tmp / "review").rename(folder / "review")


def _detail(run, record, base, journal):
    plans = []
    if base.exists():
        for folder in base.iterdir():
            if not re.fullmatch(KEY, folder.name) or folder.is_symlink():
                continue
            try:
                info = _public(folder, run)
                if "next" in info:
                    job = journal.read(info["next"], limit=1)
                    info["retry"] = bool(
                        job and job["run"]["status"] in {"failed", "cancelled", "interrupted"}
                    )
                plans.append((folder.stat().st_mtime_ns, info))
            except (KeyError, TypeError, ValueError, OSError):
                plans.append((0, dict(id=folder.name, status="invalid")))
    plans = [x for _, x in sorted(plans, key=lambda item: item[0], reverse=True)]
    if record.get("ternary"):
        folder = run.parent / "ternary-checks" / record["id"]
        if (folder / "challenge.json").is_file():
            try:
                if folder.is_symlink() or folder.parent.is_symlink():
                    raise ValueError("Invalid control folder")
                record["challenge"] = glue_feedback.challenge_counts(
                    run, record, _read(folder / "challenge.json")
                )
            except (OSError, KeyError, TypeError, ValueError):
                record["challenge"] = {"invalid": True}
        return dict(**record, status="completed", plans=plans)
    report = build_report(run)
    review = report["review"]
    comparisons = (review.get("trials") or [review]) if review else []
    feedback = None
    if run.name == "run" and (run.parent / "source.json").is_file():
        feedback = _read(run.parent / "source.json").get("feedback")
    return dict(
        **record,
        status="completed",
        search=report["search"],
        threshold=report["threshold"],
        scoring=report["scoring"],
        dockings=report["dockings"],
        feedback=feedback,
        seed=report["seed"],
        pdb=report["pdb"],
        uniprot=report["uniprot"],
        comparisons=comparisons,
        plans=plans,
    )


def _screens(server, key):
    if key:
        saved = server.journal.read(key, limit=0)
        history = [saved["run"]] if saved else []
    else:
        history = server.journal.history()
    for job in history:
        if (
            job["kind"] != "glue"
            or job["status"] != "completed"
            or not re.fullmatch(KEY, job["id"])
        ):
            continue
        run = server.root / "runs" / ("glue_" + job["id"])
        try:
            if key:
                details = glue_feedback.read_screen(run, server.journal)
            else:
                result = _read(run / "results.json")
                if (
                    run.is_symlink()
                    or result["protocol"] not in {"crbn-yy1-2", "ligopt-agent-1"}
                    or not result["review"]["recommended"]
                ):
                    continue
                cid = result["review"]["recommended"]
                names = {r["candidate_id"]: r["name"] for r in result["candidates"]}
                details = dict(ternary=True, target="CRBN–X–YY1", candidate=cid, name=names[cid])
            yield job["id"], (run, dict(id=job["id"], started=job["started"], **details))
        except (OSError, KeyError, TypeError, ValueError):
            if key:
                raise


def handle(server, match, data=None):
    key, template = match.groups()
    records = catalog(server.harness_roots)
    records.update(_screens(server, key))
    if not key:
        if data is not None:
            return 400, {"error": "input"}
        with server.lock:
            active = server.active if server.active in server.jobs else None
        return 200, {
            "active": active,
            "glue_ready": server.glue_ready(),
            "runs": sorted(
                (r for _, r in records.values()), key=lambda x: x["started"], reverse=True
            ),
        }
    if key not in records:
        job = server.status(key) if data is None and not template else None
        if job and job["status"] != "completed":
            return 200, job
        return 404, {"error": "missing"}
    run, record = records[key]
    root = server.root / "runs" / "paired-feedback"
    if root.is_symlink():
        raise ValueError("Invalid experiment root")
    base = _directory(root, key)
    if template and data is None:
        folder = _directory(base, template)
        _plan(folder, run)
        template_file = folder / "measurements.csv"
        if template_file.is_symlink() or template_file.stat().st_size > 2 * MB:
            raise ValueError("Invalid template")
        return 200, template_file.read_bytes()
    if data is None:
        return 200, _detail(run, record, base, server.journal)
    action = data.get("action")
    if record.get("ternary"):
        if action == "plan" and set(data) == {"action", *glue_feedback.SETTINGS}:
            folder = _directory(base, secrets.token_hex(16))
            glue_feedback.prepare(run, folder, {k: data[k] for k in glue_feedback.SETTINGS})
            return 201, _public(folder, run)
        if action not in {"review", "repeat"}:
            raise ValueError("A ternary assay cannot launch a single-target search")
    if action == "plan" and set(data) == {
        "action",
        "assay_id",
        "endpoint",
        "pairs",
        "min_fold",
        "simulated",
    }:
        build_report(run)
        folder = _directory(base, secrets.token_hex(16))
        experimental.prepare(
            run,
            folder,
            data["assay_id"],
            data["endpoint"],
            data["pairs"],
            data["min_fold"],
            simulated=data["simulated"],
        )
        return 201, _public(folder, run)
    folder = _directory(base, data.get("plan"))
    _plan(folder, run)
    if data.get("digest") != sha256(folder / "plan.json"):
        return 409, {"error": "changed"}
    # Multiple local Studio ports can serve a single data root.
    import fcntl

    with (folder / "plan.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == "review" and set(data) == {"action", "plan", "digest", "csv", "source"}:
            if (folder / "review").exists():
                return 409, {"error": "changed"}
            _review(folder, data)
            return 201, _public(folder, run)
        if (
            record.get("ternary")
            and action == "repeat"
            and set(data) == {"action", "plan", "digest", "report"}
        ):
            if data["report"] != sha256(folder / "review/report.json"):
                return 409, {"error": "changed"}
            report, _ = _result(folder)
            if not report["next_candidate"]:
                return 409, {"error": "qc"}
            settings = {k: report["plan"][k] for k in glue_feedback.SETTINGS}
            settings["candidate"] = report["next_candidate"]
            previous = {"id": folder.name, "report": data["report"]}
            # Retries and concurrent clients share one continuation sheet.
            child = _directory(
                base, hashlib.sha256((folder.name + data["report"]).encode()).hexdigest()[:32]
            )
            if child.exists():
                return 200, _public(child, run)
            glue_feedback.prepare(run, child, settings, previous=previous)
            return 201, _public(child, run)
        if action != "next" or set(data) != {"action", "plan", "digest", "report", "mode"}:
            raise ValueError("Unknown action")
        if data["mode"] not in {"guided", "funnel", "wide", "iterative"}:
            raise ValueError("Unknown search method")
        if data["report"] != sha256(folder / "review/report.json"):
            return 409, {"error": "changed"}
        report, task = _result(folder)
        if task is None:
            return 409, {"error": "qc"}
        if (folder / "next.json").is_file():
            previous = _read(folder / "next.json")
            job = server.status(previous["id"])
            if job and job["status"] != "failed":
                return 200, previous
            saved = server.journal.read(previous["id"])
            if saved and saved["run"]["status"] not in {"failed", "interrupted", "cancelled"}:
                return 409, {"error": "busy"}
        seed = (_read(run / "protocol.json")["seed"] + 5) % 2147483643
        followup = Followup(
            task, key, report["next_parent"], data["report"], report["simulated"], seed
        )
        child = server.start_design(followup, data["mode"])
        if not child:
            return 409, {"error": "busy"}
        write_json(folder / "next.json", {"id": child})
        return 202, {"id": child}
