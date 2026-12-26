"""Read bounded summaries from the protein Harness's own local run directories."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from .activity import visible_fields
from .chemistry import FRAGMENTS
from .mcp_tools import TOOL_NAMES
from .utils import redact, sha256

MAX_LOG = 32 * 1024 * 1024


def _file(folder, name, limit):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid Harness file")
    return path


def _read(folder, name):
    data = json.loads(_file(folder, name, 1_000_000).read_text())
    if not isinstance(data, dict):
        raise ValueError("Invalid Harness metadata")
    return data


def _label(value):
    return (
        redact(value)
        if isinstance(value, str) and re.fullmatch(r"[\w .()/-]{1,110}", value)
        else ""
    )


def _summary(folder: Path):
    protocol = _read(folder, "protocol.json")
    local = {}
    if protocol["method"] == "rsi":
        from .edit_policy import validate_policy

        policy = validate_policy(_read(folder, "edit_policy.json"))
        title = "RSI v" + str(policy["generation"])
        if folder.name == "abl1-fixed":
            title = "RSI fixed collection"
        elif folder.name == "abl1-cold":
            title += " pilot"
        meta = {"model": title}
        local = dict(method="rsi", experience_tasks=policy["tasks"],
                     observations=policy["observations"], policy_sha256=policy["sha256"])
    elif protocol["method"] == "codex":
        meta = _read(folder, "codex_metadata.json")
    else:
        raise ValueError("Wrong method")
    started = datetime.fromisoformat(protocol["started_at"])
    task = protocol["task"]
    key = hashlib.sha256(f"{folder}\0{started.isoformat()}".encode()).hexdigest()[:32]
    summary = _read(folder, "summary.json") if (folder / "summary.json").exists() else {}
    if local and summary and (summary.get("tool_caller") != "local_mcp"
                              or summary.get("api_usage", {}).get("requests") != 0):
        raise ValueError("Inconsistent local policy attribution")
    status = summary.get("status")
    count = summary.get("tool_calls")
    bundle = folder / "report"
    return dict(
        id=key,
        task=_label(task.get("task_id")) or _label(summary.get("task_id")) or "Harness",
        target=_label(task["target"].get("name")) or _label(task["target"].get("pdb_id")),
        started=started.isoformat(),
        model=_label(meta["model"]),
        authentication=meta.get("authentication")
        if meta.get("authentication") in {"api_key", "chatgpt"}
        else None,
        status=status if status in {"completed", "failed", "cancelled"} else "unconfirmed",
        count=count if type(count) is int else None,
        has_report=(status == "completed" and not bundle.is_symlink()
                    and (bundle / "manifest.json").is_file()),
        **({"glue_panel": True} if status == "completed" and folder.name in {"panel","panel_codex"}
           and task.get("task_id") == "crbn_7u8f_lwk" else {}),
        **local,
    )


def saved_panel(root, key):
    """Only server-discovered, complete 7U8F panels. Never accept a user-supplied path."""
    if not root.is_dir() or root.is_symlink() or not re.fullmatch("[0-9a-f]{32}", key):
        return None
    for run in root.iterdir():
        if run.is_symlink() or not run.is_dir():
            continue
        for name in ("panel", "panel_codex"):
            folder = run / name
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                item = _summary(folder)
                if item["id"] != key or not item.get("glue_panel"):
                    continue
                files = {
                    k:sha256(_file(folder,k,MAX_LOG))
                    for k in ("protocol.json","summary.json","tool_calls.jsonl","prescreen.json")
                }
                binding = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
                return folder, binding
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                continue
    return None


def _edit_summary(arguments, observation):
    """Project only bounded vocabulary, indices and IDs, excluding user/model prose."""
    inputs, outputs = visible_fields(arguments), visible_fields(observation)
    edits = arguments.get("edits")
    if isinstance(edits, list) and len(edits) <= 16:
        inputs["edits"] = [
            {k: e[k] for k in ("operation", "atom_index", "fragment_smiles")}
            for e in edits
            if isinstance(e, dict)
            and e.get("operation") in ("attach", "remove_terminal", "replace_atom")
            and type(e.get("atom_index")) is int
            and 0 <= e["atom_index"] < 10000
            and e.get("fragment_smiles") in (*FRAGMENTS, "", "C", "N", "O", "F", "Br", "Cl", "S")
        ]
    ids = arguments.get("evidence_ids")
    if isinstance(ids, list) and len(ids) <= 16 and all(type(i) is int and 0 < i <= 10000 for i in ids):
        inputs["evidence_ids"] = ids
    children = observation.get("candidates")
    if isinstance(children, list) and len(children) <= 16:
        outputs["candidates"] = [visible_fields(c) for c in children if isinstance(c, dict)]
    return inputs, outputs


def _calls(folder: Path):
    """Only completed lines describe a returned tool call. No model tokens or transcripts."""
    if not (folder / "tool_calls.jsonl").exists():
        return []
    calls = []
    with _file(folder, "tool_calls.jsonl", MAX_LOG).open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if (
                len(calls) >= 1000
                or row["index"] != len(calls) + 1
                or row["tool"] not in TOOL_NAMES
            ):
                raise ValueError("Unexpected tool log")
            observation = row["result"]
            if not isinstance(observation, dict) or not isinstance(row["arguments"], dict):
                raise ValueError("Malformed tool log")
            inputs = visible_fields(row["arguments"])
            outputs = visible_fields(observation)
            if row["tool"] == "edit_ligand":
                inputs, outputs = _edit_summary(row["arguments"], observation)
            if row["tool"] == "submit_candidate" and isinstance(observation.get("submitted"), dict):
                outputs["submitted"] = visible_fields(observation["submitted"])
            calls.append(
                dict(
                    index=row["index"],
                    tool=row["tool"],
                    failed="error" in observation and "candidate_id" not in observation,
                    input=inputs,
                    observation=outputs,
                )
            )
    return calls


REPORT_FILES = (
    "report.html", "report.pdf", "candidates.csv", "candidates.sdf",
    "review.sdf", "tools.csv", "report.json",
)


def _downloads(folder):
    """Offer only exports bound to this completed search. Keep raw model logs local."""
    bundle = folder / "report"
    if not bundle.is_dir() or bundle.is_symlink():
        return {}
    try:
        manifest = _read(bundle, "manifest.json")
        audit = _read(bundle, "audit.json")
        if (manifest.get("audit.json") != sha256(bundle / "audit.json")
                or audit["summary_sha256"] != sha256(_file(folder, "summary.json", 1_000_000))
                or audit["tool_calls_sha256"] != sha256(_file(folder, "tool_calls.jsonl", MAX_LOG))):
            return {}
        names = REPORT_FILES
        if (folder / "edit_policy.json").is_file():
            if manifest.get("edit_policy.json") != sha256(_file(folder,"edit_policy.json",1_000_000)):
                return {}
            if audit.get("advice"):
                for name in ("model_turns.jsonl", "decisions.jsonl"):
                    if manifest.get(name) != sha256(_file(folder, name, MAX_LOG)):
                        return {}
                names += ("advice.csv", "edit_policy.json")
            else:
                names += ("review_trials.csv", "edit_policy.json")
        return {name: manifest[name] for name in names if name in manifest}
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def harness_history(roots, key=None, artifact=None):
    """A request selects an opaque ID. Only the server selects filesystem paths."""
    rows = []
    for root in dict.fromkeys(roots):
        if root.is_symlink() or not root.is_dir():
            continue
        folders = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()]
        # Only standalone examples are listed. Batch learning and validation runs remain private.
        examples = [p / "experiments" for p in folders if p.name.startswith("rsi_")]
        extras = [p for d in examples if d.is_dir() and not d.is_symlink()
                  for p in d.iterdir() if p.is_dir() and not p.is_symlink()]
        # Glue runs keep a distinct binary harness ledger under the ternary report.
        panels = [p / name for p in folders for name in ("panel", "panel_codex")]
        for folder in folders + panels + extras:
            if folder.is_symlink() or not any(
                (folder / name).is_file() for name in ("codex_metadata.json", "edit_policy.json")
            ):
                continue
            try:
                item = _summary(folder)
            except (OSError, AttributeError, ValueError, KeyError, TypeError):
                continue
            if key is None:
                rows.append(item)
            elif item["id"] == key:
                downloads = _downloads(folder) if item["status"] == "completed" else {}
                if artifact is not None:
                    if artifact not in downloads:
                        return None
                    try:
                        data = _file(folder / "report", artifact, 5_000_000).read_bytes()
                    except (OSError, ValueError):
                        return None
                    return data if hashlib.sha256(data).hexdigest() == downloads[artifact] else None
                try:
                    calls = _calls(folder)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    return {"error": "invalid_log"}
                return {**item, "calls": calls, "count_matches": item["count"] == len(calls),
                        "downloads": list(downloads)}
    return sorted(rows, key=lambda row: row["started"], reverse=True) if key is None else None
