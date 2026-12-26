"""Loopback-only companion for LigOpt Studio. No file paths or commands from clients."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import requests

from . import experiment_studio, openai_api
from .activity import TERMINAL, Journal, activity
from .benchmark_download import DATA_ROOT
from .codex_harness import DEFAULT_CODEX_MODEL
from .design import Followup, run_design
from .harness_history import harness_history, saved_panel
from .literature import CitationError, lookup_citation
from .research import PURPOSES, Question, Review, archives
from .rsi_history import comparisons
from .target_input import MAX_BYTES, TargetError, catalog, validate_id
from .utils import redact, sha256, write_json

STATIC = re.compile(r"/(?:index\.html|style\.css|[a-z-]+\.js|assets/[\w.-]+)")
JOB = re.compile(r"/api/design/([a-f0-9]{32})")
MODES = {
    "iterative": {"strategy": "iterative"},
    "wide": {},
    "funnel": {"search_dockings": 9},
    "guided": {"strategy": "guided"},
}


class Studio(ThreadingHTTPServer):
    def __init__(self, web: Path, root: Path, port: int):
        self.web = web.resolve()
        if not (self.web / "design.js").is_file():
            raise ValueError("LigOpt Studio web root missing. Specify --web-root")
        self.root = root.resolve()
        self.harness_roots = [self.root / "runs"]
        if self.root == Path(DATA_ROOT).resolve():
            self.harness_roots.append(Path(__file__).resolve().parents[2] / "runs")
        self.lock = threading.Lock()
        self.journal = Journal(self.root)
        self.check_lock = threading.Lock()
        self.panel_check = threading.Lock()
        self.review_slots = threading.BoundedSemaphore(4)
        self.jobs = {}
        self.active = None
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{host}:{self.server_port}" for host in ("127.0.0.1", "localhost")}

    def glue_ready(self):
        return (self.root / "datasets/crbn_yy1/prepared/inputs.json").is_file()

    def panel_result(self, panel_id, panel):
        path, fingerprint = panel
        key = self.journal.completed_panel(panel_id, fingerprint)
        if not key and re.fullmatch("glue_[0-9a-f]{32}", path.parent.name):
            key = path.parent.name[5:]
        if not key:
            return None
        saved = self.journal.export(key)
        if not saved or saved["run"]["kind"] != "glue" or saved["run"]["status"] != "completed":
            return None
        folder = self.root / "runs" / ("glue_" + key)
        meta = folder / "panel_source.json"
        if folder.is_symlink() or meta.is_symlink() or not meta.is_file():
            raise ValueError("Missing verified panel source")
        source = json.loads(meta.read_text())
        if source["path"] != str(path.resolve()):
            raise ValueError("Wrong panel source")
        if any(source["sha256"][name] != sha256(path / name)
               for name in ("protocol.json", "summary.json", "tool_calls.jsonl")):
            raise ValueError("Changed panel source")
        # A journal entry protects against duplicate work. It does not guarantee
        # that the report is still readable or unchanged since the original run.
        result = folder / "results.json"
        menu = folder / "prescreen.json"
        final = saved["events"][-1]
        if (final["event"] != "task.completed"
                or result.is_symlink() or not result.is_file()
                or result.stat().st_size > 5_000_000
                or json.loads(result.read_bytes()) != final["data"]
                or menu.is_symlink() or not menu.is_file()
                or sha256(menu) != sha256(path / "prescreen.json")):
            raise ValueError("Changed review or prescreen")
        manifest = final["data"]["artifacts"]
        required = {"report.html", "CRBN_YY1.pdf", "candidates.sdf", "comparison.csv"}
        if not isinstance(manifest, dict) or not required.issubset(manifest):
            raise ValueError("Incomplete review exports")
        for name, checksum in manifest.items():
            file = folder / name
            if (Path(name).name != name or file.is_symlink() or not file.is_file()
                    or not 0 < file.stat().st_size <= 5_000_000 or sha256(file) != checksum):
                raise ValueError("Changed review export")
        return key

    def start_glue(self, model=None, *, panel=None):
        """Start the molecular agent, or explicitly replay a legacy archive."""
        if panel and model:
            raise ValueError("A saved panel cannot request a model")
        with self.lock:
            if self.active:
                return None
            key = secrets.token_hex(16)
            claimed = self.journal.emit(
                key, "task.created", "parent",
                {"question": "CRBN–X–YY1 · LWK (7U8F)" + (" · 面板复核" if panel else ""),
                 "workflow": "crbn_yy1", "requested_model": model,
                 **({"harness_id":panel[0],"panel_sha256":panel[2]} if panel else {})},
                actor="user", kind="glue",
            )
            if not claimed:
                return None
            self.active = key
            try:
                threading.Thread(target=self._glue_worker, args=(key, model, panel), daemon=False).start()
            except RuntimeError:
                self.active = None
                self.journal.emit(key, "task.failed", "report",
                                  {"reason": "glue_failed", "stage": "parent"}, status="failed")
                raise
            return key

    def _glue_worker(self, key, model, panel=None):
        folder = self.root / "runs" / f"glue_{key}"
        stage = "parent"

        def progress(name, fields):
            nonlocal stage
            if name != "completed":
                stage = name
                self.journal.emit(key, "stage.started", stage, fields)

        def observe(event, payload, parent):
            actor = "rule"
            if event == "tool.started" and not panel:
                actor = "model"
            elif event in {"tool.completed", "tool.failed"}:
                actor = "tool"
            return self.journal.emit(key, event, stage, payload, parent=parent, actor=actor)

        token = activity.set(observe)
        try:
            from .glue_run import run_glue

            options = {"model": model} if model else {}
            if panel:
                if saved_panel(self.root / "runs", panel[0]) != panel[1:]:
                    raise ValueError("Changed panel")
                options = {"panel":panel[1]}
            report = run_glue(self.root, folder, progress=progress, **options)
            if panel and saved_panel(self.root / "runs", panel[0]) != panel[1:]:
                raise ValueError("Panel changed during review")
            report.pop("output_directory")
            self.journal.emit(key, "task.completed", "report", report, status="completed")
        except Exception as exc:
            self.journal.emit(
                key, "task.failed", "report", {"reason": str(exc) if isinstance(exc, openai_api.ModelError) else "glue_failed", "stage": stage},
                status="failed",
            )
            write_json(folder / "failure.json", {"error": redact(str(exc)), "stage": stage})
        finally:
            activity.reset(token)
            with self.lock:
                self.active = None

    def start_design(self, target, mode="wide"):
        with self.lock:
            if self.active:
                return None
            key = secrets.token_hex(16)
            followup = target if isinstance(target, Followup) else None
            self.journal.emit(
                key,
                "task.created",
                "resolve",
                {
                    "question": (followup.task.target.name if followup else
                                 target if isinstance(target, str) else "Local PDB"),
                    **({"parent_run": followup.parent_run, "parent_candidate": followup.parent_candidate,
                        "simulated": followup.simulated, "report_sha256": followup.report_sha256}
                        if followup else {}),
                    "mode": mode,
                    "workflow": "design",
                },
                actor="user",
                kind="design",
            )
            self.active = key
            self.jobs[key] = {
                "id": key,
                "stage": "resolve",
                "status": "running",
                "stages": [],
                "mode": mode,
            }
            threading.Thread(target=self._worker, args=(key, target, mode), daemon=False).start()
            return key

    def _worker(self, key, target, mode):
        folder = self.root / "runs" / f"studio_{key}"
        print(f"Design output {folder}", flush=True)

        def progress(stage):
            if stage != "completed":
                self.journal.emit(key, "stage.started", stage, {"stage": stage})
                with self.lock:
                    job = self.jobs[key]
                    job["stage"] = stage
                    job["stages"].append(stage)

        def observe(event, payload, parent):
            return self.journal.emit(key, event, self.jobs[key]["stage"], payload, parent=parent)

        token = activity.set(observe)
        outcome = {"status": "failed", "reason": "calculation"}
        try:
            run_design(target, folder, root=self.root, progress=progress, **MODES[mode])
            outcome = {"status": "completed", "stage": "completed"}
        except Exception as exc:
            if self.jobs[key]["stage"].startswith("round_") or self.jobs[key]["stage"] in {
                "pool",
                "shortlist",
                "selection",
                "review",
                "report",
            }:
                outcome["reason"] = "calculation"
            elif isinstance(exc, requests.RequestException):
                outcome["reason"] = "network"
            elif isinstance(exc, TargetError):
                outcome["reason"] = exc.reason
            elif isinstance(exc, ValueError):
                outcome["reason"] = "input"
            write_json(folder / "failure.json", {"error": redact(str(exc)), **outcome})
        finally:
            activity.reset(token)
            try:
                self.journal.emit(
                    key, "task." + outcome["status"], "report", outcome, status=outcome["status"]
                )
            finally:
                with self.lock:
                    self.jobs[key].update(outcome)
                    self.active = None

    def status(self, key):
        if not re.fullmatch("[a-f0-9]{32}", key):
            return None
        folder = self.root / "runs" / f"studio_{key}"
        with self.lock:
            if key not in self.jobs:
                # A completed local job can be reopened after restarting the server.
                if not (folder / "design.json").is_file():
                    return None
                self.jobs[key] = {
                    "id": key,
                    "status": "completed",
                    "stage": "completed",
                    "stages": [],
                }
            state = dict(self.jobs[key])
            state["stages"] = list(state["stages"])
        if state["status"] == "completed":
            state["result"] = json.loads((folder / "design.json").read_text())
        elif state["status"] == "running":
            state["dockings"] = sum(
                len(list(folder.glob(path + "/*/docking.json")))
                for path in ("screen", "run/candidates", "run/selection", "run/review/*")
            )
        return state


class Handler(BaseHTTPRequestHandler):
    server: Studio

    def log_message(self, *args):
        pass

    def send_data(self, status, value, content_type="application/json"):
        if not isinstance(value, bytes):
            value = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(value)
        except (BrokenPipeError, ConnectionResetError):
            # Page reloads can close a polling request while the local job continues.
            pass

    def allowed(self):
        host = self.headers.get("Host")
        return host in self.server.hosts and self.headers.get("Origin") in (None, "http://" + host)

    def do_GET(self):
        if not self.allowed():
            return self.send_data(403, {})
        path = urlsplit(self.path).path
        if path.startswith("/api/research"):
            return self.research_get(path)
        if path.startswith("/api/experiments"):
            return self.experiments()
        if path == "/api/design":
            return self.send_data(
                200, {"format": "ligopt-studio-1", "library": sorted(catalog(self.server.root))}
            )
        citation = re.fullmatch(r"/api/paper/(pubmed|semantic-scholar)/([1-9][0-9]{0,8})", path)
        if citation:
            if self.headers.get("X-LigOpt-Paper") != "1" or self.path != path:
                return self.send_data(403, {})
            try:
                return self.send_data(200, lookup_citation(*citation.groups()))
            except CitationError as exc:
                return self.send_data(exc.status, {"error": str(exc)})
        match = JOB.fullmatch(path)
        if match:
            job = self.server.status(match[1])
            return self.send_data(200 if job else 404, job or {})
        if path == "/":
            path = "/index.html"
        if STATIC.fullmatch(path):
            file = (self.server.web / path[1:]).resolve()
            if file.is_relative_to(self.server.web) and file.is_file():
                mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                return self.send_data(200, file.read_bytes(), mime)
        self.send_data(404, {})

    def continue_panel(self, key, fingerprint=None):
        """A continuation can launch local calculations only. Never fall back to new edits."""
        from .glue_run import plan_review

        if not self.server.glue_ready():
            return self.send_data(409, {"error": "glue_unprepared"})
        panel = saved_panel(self.server.root / "runs", key)
        if not panel:
            return self.send_data(404, {})
        if fingerprint is not None and fingerprint != panel[1]:
            return self.send_data(409, {"error":"integrity"})
        try:
            done = self.server.panel_result(key, panel)
            if done:
                return self.send_data(200, {"id":done, "reused":True, "api_requests":0})
            if fingerprint is None:
                if not self.server.panel_check.acquire(blocking=False):
                    return self.send_data(429, {"error":"busy"})
                try:
                    plan = plan_review(self.server.root, panel[0])
                    if saved_panel(self.server.root / "runs", key) != panel:
                        raise ValueError("Changed panel")
                finally:
                    self.server.panel_check.release()
                return self.send_data(200, {**plan, "panel_sha256":panel[1]})
            job = self.server.start_glue(panel=(key, *panel))
            if not job:
                return self.send_data(409, {"error":"busy"})
            return self.send_data(202, {"id":job,"api_requests":0})
        except BlockingIOError:
            return self.send_data(409, {"error":"busy"})
        except (ValueError, RuntimeError, OSError, KeyError, TypeError):
            return self.send_data(409, {"error":"integrity"})

    def research_get(self, path):
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            return self.send_data(403, {})
        journal = self.server.journal
        if path == "/api/research":
            return self.send_data(
                200,
                dict(
                    format="ligopt-research-1",
                    harness=dict(
                        model=DEFAULT_CODEX_MODEL,
                        authentication=["api_key"], provider="openai",
                        review_checks=list(PURPOSES),
                        crbn_yy1=self.server.glue_ready(),
                    ),
                    archives=archives(self.server.root),
                    history=journal.history(),
                ),
            )
        artifact = re.fullmatch(
            r"/api/research/([a-f0-9]{32})/(c[0-9]{4}\.(?:sdf|cif)|candidates\.(?:csv|sdf)|report\.html|comparison\.csv|shortlist\.sdf|CRBN_YY1\.pdf|review\.json|results\.json)", path
        )
        if artifact:
            key, name = artifact.groups()
            folder = self.server.root / "runs" / f"glue_{key}"
            file = folder / name
            try:
                saved = journal.export(key)
            except (ValueError, KeyError):
                return self.send_data(409, {"error": "integrity"})
            if (not saved or saved["run"]["kind"] != "glue"
                    or saved["run"]["status"] != "completed" or folder.is_symlink()
                    or file.is_symlink() or not file.is_file() or file.stat().st_size > 5_000_000):
                return self.send_data(404, {})
            data = file.read_bytes()
            report = saved["events"][-1]["data"]
            # Older archives contain digests for the primary exports only.
            digest = report.get("artifacts", {}).get(name)
            if digest and hashlib.sha256(data).hexdigest() != digest:
                return self.send_data(409, {"error": "integrity"})
            if name == "results.json":
                try:
                    if json.loads(data) != report:
                        return self.send_data(409, {"error": "integrity"})
                except ValueError:
                    return self.send_data(409, {"error": "integrity"})
            return self.send_data(200, data, "application/octet-stream")
        inventory = re.fullmatch(r"/api/research/harness/([a-f0-9]{32})/panel-plan", path)
        if inventory:
            return self.continue_panel(inventory[1])
        if path == "/api/research/rsi":
            return self.send_data(200, comparisons(self.server.root / "runs"))
        comparison = re.fullmatch(r"/api/research/rsi/([a-f0-9]{32})/([a-z0-9_.]+)", path)
        if comparison:
            data = comparisons(self.server.root / "runs", *comparison.groups())
            if data is None:
                return self.send_data(404, {})
            return self.send_data(200, data, "application/octet-stream")
        export = re.fullmatch(r"/api/research/harness/([a-f0-9]{32})/([a-z_.]+)", path)
        if export:
            data = harness_history(self.server.harness_roots, export[1], artifact=export[2])
            if data is None:
                return self.send_data(404, {})
            return self.send_data(200, data, "application/octet-stream")
        harness = re.fullmatch(r"/api/research/harness(?:/([a-f0-9]{32}))?", path)
        if harness:
            item = harness_history(self.server.harness_roots, harness[1])
            if item is None:
                return self.send_data(404, {})
            return self.send_data(409 if isinstance(item, dict) and "error" in item else 200, item)
        route = re.fullmatch(r"/api/research/([a-f0-9]{32})(/events|/export)?", path)
        if not route:
            return self.send_data(404, {})
        key, action = route.groups()
        if action != "/events":
            try:
                result = journal.export(key)
            except (ValueError, KeyError):
                return self.send_data(409, {"error": "integrity"})
            return self.send_data(200 if result else 404, result or {})
        try:
            cursor = int(
                self.headers.get("Last-Event-ID")
                or parse_qs(urlsplit(self.path).query).get("after", ["0"])[0]
            )
        except ValueError:
            return self.send_data(400, {})
        batch = journal.read(key, cursor, 128)
        if not batch:
            return self.send_data(404, {})
        if not 0 <= cursor <= batch["run"]["last_seq"]:
            return self.send_data(400, {})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            while True:
                for event in batch["events"]:
                    cursor = event["seq"]
                    self.wfile.write(f"id: {cursor}\ndata: {json.dumps(event)}\n\n".encode())
                if cursor >= batch["run"]["last_seq"]:
                    if batch["run"]["status"] in TERMINAL:
                        self.wfile.write(b"event: end\ndata: {}\n\n")
                        return
                    with journal.changed:
                        if not journal.changed.wait_for(
                            lambda: journal.read(key, cursor, 1)["events"], timeout=8
                        ):
                            self.wfile.write(b": keepalive\n\n")
                batch = journal.read(key, cursor, 128)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def research_post(self):
        if self.headers.get("X-LigOpt-Research") != "1":
            return self.send_data(403, {})
        journal = self.server.journal
        continuation = re.fullmatch(
            r"/api/research/harness/([a-f0-9]{32})/panel-review/([a-f0-9]{64})", self.path
        )
        if continuation:
            if self.headers.get("Content-Length") != "0" or "Transfer-Encoding" in self.headers:
                return self.send_data(400, {"error":"preset_only"})
            return self.continue_panel(*continuation.groups())
        if self.path in ("/api/research/glue", "/api/research/glue/openai"):
            if self.headers.get("Content-Length") != "0" or "Transfer-Encoding" in self.headers:
                return self.send_data(400, {"error": "preset_only"})
            if not self.server.glue_ready():
                return self.send_data(409, {"error": "glue_unprepared"})
            model = DEFAULT_CODEX_MODEL if self.path.endswith("/openai") else None
            if model:
                try:
                    openai_api.api_key()
                except openai_api.ModelError as exc:
                    return self.send_data(409,{"error":str(exc)})
            key = self.server.start_glue(model)
            return self.send_data(202, {"id": key}) if key else self.send_data(409, {"error": "busy"})
        if self.path in {"/api/research/check", "/api/research/check-api"}:
            from .review_agent import check_access

            if not self.server.check_lock.acquire(blocking=False):
                return self.send_data(429, {"error": "busy"})
            try:
                return self.send_data(200, check_access(api=self.path.endswith("-api")))
            finally:
                self.server.check_lock.release()
        cancel = re.fullmatch(r"/api/research/([a-f0-9]{32})/cancel", self.path)
        if cancel:
            key = cancel[1]
            run = journal.read(key, limit=0)
            if not run or run["run"]["kind"] != "research":
                return self.send_data(404, {})
            seq = journal.emit(
                key,
                "task.cancelled",
                "report",
                {"reason": "user_stop"},
                actor="user",
                status="cancelled",
            )
            return self.send_data(200 if seq else 409, {"id": key})
        if self.path != "/api/research":
            return self.send_data(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < size <= 26_000_000
                or "Transfer-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError
            self.connection.settimeout(15)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError
            question = Question.model_validate_json(raw)
            if not question.question.strip() or (
                question.previous and not journal.read(question.previous, limit=0)
            ):
                raise ValueError
        except (ValueError, TimeoutError):
            return self.send_data(400, {"error": "invalid_request"})
        if not self.server.review_slots.acquire(blocking=False):
            return self.send_data(429, {"error": "busy"})
        key = secrets.token_hex(16)

        def run():
            try:
                Review(journal, self.server.root, key, question).run()
            finally:
                self.server.review_slots.release()

        try:
            journal.emit(key, "task.created", "understand", question.state(), actor="user")
            threading.Thread(target=run, daemon=False).start()
        except Exception:
            self.server.review_slots.release()
            raise
        return self.send_data(202, {"id": key})

    def experiments(self):
        match = experiment_studio.ROUTE.fullmatch(self.path)
        if not match or self.headers.get("X-LigOpt-Experiment") != "1":
            return self.send_data(403, {})
        data = None
        try:
            if self.command == "POST":
                size = int(self.headers.get("Content-Length", "0"))
                if (not 0 < size <= experiment_studio.MAX_BODY or "Transfer-Encoding" in self.headers
                        or self.headers.get_content_type() != "application/json" or match[2]):
                    raise ValueError
                self.connection.settimeout(20)
                raw = self.rfile.read(size)
                data = json.loads(raw)
                if len(raw) != size or not isinstance(data, dict):
                    raise ValueError
            status, result = experiment_studio.handle(self.server, match, data)
            mime = "text/csv; charset=utf-8" if isinstance(result, bytes) else "application/json"
            return self.send_data(status, result, mime)
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
            # Never include local filenames or the submitted measurement data in responses.
            reason = "input"
            if str(exc).startswith(("Each measurement", "Missing planned", "Duplicate or mismatched",
                                    "Use the original", "qc must", "Expected a", "Supply a separate")):
                reason = "measurements"
            elif isinstance(exc, OSError) or "changed" in str(exc):
                reason = "changed"
            return self.send_data(400, {"error": reason})

    def do_POST(self):
        if self.allowed() and self.path.startswith("/api/experiments"):
            return self.experiments()
        if self.allowed() and self.path.startswith("/api/research"):
            return self.research_post()
        if (
            not self.allowed()
            or self.headers.get("X-LigOpt-Design") != "1"
            or self.path != "/api/design"
        ):
            return self.send_data(403, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES or "Transfer-Encoding" in self.headers:
                raise ValueError
            self.connection.settimeout(15)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError
            mime = self.headers.get_content_type()
            if mime == "application/json" and size <= 128:
                payload = json.loads(raw)
                if not isinstance(payload, dict) or set(payload) != {"target"}:
                    raise ValueError
                target = validate_id(payload["target"])
            elif mime == "application/octet-stream" and b"ATOM  " in raw and b"\0" not in raw:
                target = raw
            else:
                raise ValueError
        except (ValueError, TimeoutError):
            return self.send_data(400, {"error": "input"})
        mode = self.headers.get("X-LigOpt-Search", "wide")
        if mode not in MODES:
            return self.send_data(400, {"error": "input"})
        key = self.server.start_design(target, mode)
        if not key:
            return self.send_data(409, {"error": "busy"})
        self.send_data(202, {"id": key})


def serve(web: Path, root: Path, port: int):
    with Studio(web, root, port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return {"status": "stopped"}
