"""Read-only lookup of locally sealed RSI comparisons. Include no raw model prose or paths."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections import Counter

from .edit_policy import validate_policy
from .harness_history import _file, _read
from .utils import sha256

ARTIFACTS = (
    "index.html",
    "report.pdf",
    "comparisons.csv",
    "review.csv",
    "submitted.sdf",
    "tool_calls.csv",
    "policy.json",
    "traces.zip",
)
BINDINGS = ("protocol.json", "selection.json", "validation.json", "reserved.json")
STREAM_ARTIFACTS = tuple(n for n in ARTIFACTS if n != "policy.json") + ("executions.csv",)
SUMMARY_ARTIFACTS = (
    "index.html",
    "report.pdf",
    "structures.csv",
    "edits.csv",
    "matched.csv",
    "pools.csv",
    "abl1.sdf",
    "glue.sdf",
)
ARMS = ("cold", "first", "fixed", "rolling")
LINEAGE_ARTIFACTS = (
    "index.html",
    "analysis.json",
    "report.pdf",
    "measurements.csv",
    "all_poses.sdf",
    "children.sdf",
    "proposals.csv",
    "traces.zip",
    "poses/analysis.json",
    "poses/index.html",
    "poses/manifest.json",
    "poses/poses.csv",
    "poses/poses.sdf",
)


def _stream(folder):
    """Surface only completed prequential checks. They cannot supply a deployable policy."""
    run, report = folder / "run", folder / "release"
    if any(p.is_symlink() or not p.is_dir() for p in (run, report)):
        raise ValueError("Missing stream or report")
    manifest = _read(report, "manifest.json")
    if set(manifest) != {*STREAM_ARTIFACTS, "analysis.json"} or not all(
        re.fullmatch("[a-f0-9]{64}", val) for val in manifest.values()
    ):
        raise ValueError("Invalid stream export list")
    for name in STREAM_ARTIFACTS:
        _file(report, name, 64_000_000)
    analysis = _file(report, "analysis.json", 8_000_000).read_bytes()
    if hashlib.sha256(analysis).hexdigest() != manifest["analysis.json"]:
        raise ValueError("Changed stream summary")
    summary = json.loads(analysis)
    protocol = _read(run, "protocol.json")
    raw = _file(run, "results.json", 8_000_000).read_bytes()
    results = json.loads(raw)
    primary = results["primary"]
    unseen = folder.name.startswith("rsi_holdout_")
    if unseen:
        if (
            set(results["arms"]) != set(ARMS)
            or set(protocol["policies"]) != set(ARMS)
            or len(set(protocol["policies"].values())) != len(ARMS)
            or any(not re.fullmatch("[a-f0-9]{64}", v) for v in protocol["policies"].values())
            or primary["rolling"]["tasks"] != 33
            or results["totals"]["tasks"] != 132
            or summary["training"] != 0
            or summary["comparisons"]["all"]["scores"] != primary
        ):
            raise ValueError("Unbound frozen-policy panel")
        tasks_by_id = None
        for arm in ARMS:
            payload = _file(run, arm + ".json", 8_000_000).read_bytes()
            rows = json.loads(payload)
            cohort = {r["task_id"]: r["target"] for r in rows}
            if (
                hashlib.sha256(payload).hexdigest() != results["arms"][arm]
                or len(cohort) != 33
                or len(rows) != 33
                or set(Counter(cohort.values()).values()) != {3}
                or (tasks_by_id is not None and cohort != tasks_by_id)
                or any(
                    r["wave"] != 5
                    or r["split"] != "probe"
                    or r["policy"] != protocol["policies"][arm]
                    or type(r["passed"]) is not bool
                    for r in rows
                )
                or sum(r["passed"] for r in rows) != primary[arm]["passed"]
            ):
                raise ValueError("Inconsistent panel assignments")
            tasks_by_id = cohort
    elif (
        results["waves"]
        != {str(w): sha256(_file(run, f"wave{w}.json", 12_000_000)) for w in range(1, 5)}
        or summary["comparisons"]["primary"]["scores"] != primary
        or summary["comparisons"]["all"]["scores"] != results["all_probes"]
    ):
        raise ValueError("Unbound original comparison")
    if (
        protocol["format"] != ("ligopt-unseen-1" if unseen else "ligopt-stream-1")
        or protocol["minimum"] != 0.5
        or protocol["paired_seeds"] != [2027, 2028, 2029]
        or protocol["seed"] != 2026
        or results["protocol"] != sha256(run / "protocol.json")
        or results["replay_sha256"] != sha256(_file(run, "replay.json", 12_000_000))
        or summary["protocol"] != protocol
        or summary["totals"] != results["totals"]
        or any(
            results["totals"][k] != 0 for k in ("api_requests", "tool_errors", "cached_evaluations")
        )
        or set(primary) != set(ARMS)
    ):
        raise ValueError("Unbound stream report")
    tasks = primary["rolling"]["tasks"]
    if (
        type(tasks) is not int
        or not all(
            type(d["passed"]) is int
            and type(d["tasks"]) is int
            and 0 <= d["passed"] <= d["tasks"] == tasks <= 100_000
            for d in primary.values()
        )
        or tasks <= 0
    ):
        raise ValueError("Invalid paired counts")
    key = hashlib.sha256(
        (
            folder.name
            + "|"
            + hashlib.sha256(raw).hexdigest()
            + "|"
            + sha256(report / "manifest.json")
        ).encode()
    ).hexdigest()[:32]
    return dict(
        id=key,
        kind="holdout" if unseen else "stream",
        tasks=tasks,
        downloads=list(STREAM_ARTIFACTS),
        passes={k: item["passed"] for k, item in primary.items()},
    ), manifest


def _abl1(folder):
    """Bind the sensitivity panel to the earlier sealed screen and its paired confirmation."""
    screen, run = folder / "release", folder / "run"
    panel, report = folder / "stability", folder / "sensitivity"
    for path in (screen, run, panel, report, screen / "poses"):
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Expected the complete local study")
    study = _read(run, "results.json")
    lock = _read(run, "lock.json")
    lock_sha = sha256(run / "lock.json")
    old = _read(screen, "manifest.json")
    history = _read(screen, "analysis.json")
    protocol = _read(panel, "protocol.json")
    result = _read(panel, "results.json")
    data = _read(report, "analysis.json")
    manifest = _read(report, "manifest.json")
    cids = sorted(data["candidates"])
    allowed = [
        "index.html",
        "report.pdf",
        "paired.csv",
        "poses.sdf",
        *(cid + ".sdf" for cid in cids),
    ]
    if (
        not 1 <= len(cids) <= 4
        or not all(re.fullmatch(r"c[0-9]{4,6}", k) for k in cids)
        or set(old) != set(LINEAGE_ARTIFACTS)
        or set(manifest)
        != {*allowed, "analysis.json", "protocol.json", "results.json", "workers.json"}
        or not all(re.fullmatch("[0-9a-f]{64}", s) for s in [*old.values(), *manifest.values()])
        or old["analysis.json"] != sha256(screen / "analysis.json")
        or history["source"] != sha256(run / "results.json")
        or history["format"] != "abl1-lineage-report-1"
        or history["lock"] != lock_sha
        or study["locked"] != lock_sha
        or history["study"] != sha256(_file(run, "protocol.json", 1_000_000))
        or history["study"] != lock["protocol"]
        or study["workers"] != sha256(_file(run, "workers.json", 8_000_000))
        or protocol["format"] != "abl1-stability-1"
        or protocol["source"]["lock.json"] != lock_sha
        or protocol["source"]["results.json"] != history["source"]
        or data["format"] != "ligopt-abl1-stability-report-1"
        or data["lock"] != lock_sha
        or data["primary"] != 4
        or protocol["primary_effort"] != 4
        or protocol["efforts"] != [2, 4, 8]
        or len(set(protocol["seeds"])) != 16
        or protocol["seeds"] != data["seeds"]
        or protocol["task"]["min_improvement"] != 0.5
        or result["n"] != 48 * (len(cids) + 1)
        or result["comparisons"] != 48 * len(cids)
        or data["summary"] != result["summary"]
        or sorted(data["summary"]) != cids
        or data["protocol"] != result["protocol"]
        or data["source"] != sha256(panel / "results.json")
        or result["protocol"] != sha256(panel / "protocol.json")
        or result["workers"] != sha256(_file(panel, "workers.json", 8_000_000))
        or any(sha256(_file(report, k, 64_000_000)) != checksum for k, checksum in manifest.items())
        or manifest["results.json"] != data["source"]
        or manifest["protocol.json"] != data["protocol"]
        or manifest["workers.json"] != result["workers"]
        or any(manifest[k] != result["artifacts"][k] for k in ("paired.csv", "poses.sdf"))
        or any(x["api_requests"] != 0 for x in (study, history, data, result, protocol))
    ):
        raise ValueError("Inconsistent ABL1 comparison")
    selected = {k: v["selected"] for k, v in study["summary"].items()}
    if (
        len(selected) != 4
        or selected != protocol["arms"]
        or set(selected.values()) - {"c0000"} != set(cids)
        or any(lock[k]["selected"] != v for k, v in selected.items())
    ):
        raise ValueError("Unbound selection")
    counts = {}
    for cid in cids:
        item = data["candidates"][cid]
        stats = data["summary"][cid]["4"]
        if (
            item["sha256"] != manifest[cid + ".sdf"]
            or len(item["checks"]) != 7
            or any(
                study["summary"][k]["confirmation_gains"] != item["checks"]
                for k, v in selected.items()
                if v == cid
            )
            or stats["total"] != 16
            or type(stats["passed"]) is not int
            or not 0 <= stats["passed"] <= stats["valid"] <= 16
        ):
            raise ValueError("Invalid paired counts")
        counts[cid] = dict(
            passed=stats["passed"], checks=sum(x is not None and x >= 0.5 for x in item["checks"])
        )
    identity = "|".join(
        [folder.name, sha256(screen / "manifest.json"), sha256(report / "manifest.json")]
    )
    key = hashlib.sha256(identity.encode()).hexdigest()[:32]
    return dict(id=key, kind="abl1", counts=counts, downloads=[*allowed, "lineages.zip"]), manifest


def _lineage_zip(folder):
    """Keep relative links to the 3D viewer intact. Include only verified predeclared files."""
    hashes = _read(folder, "manifest.json")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name in (*LINEAGE_ARTIFACTS, "manifest.json"):
            payload = _file(folder, name, 32_000_000).read_bytes()
            if name != "manifest.json" and hashlib.sha256(payload).hexdigest() != hashes[name]:
                raise ValueError("Changed lineage export")
            if len(payload) + buf.tell() > 64_000_000:
                raise ValueError("Oversized lineage export")
            archive.writestr(zipfile.ZipInfo(name), payload)
    return buf.getvalue()


def _load(folder):
    report = folder / "release"
    if not report.is_dir() or report.is_symlink():
        raise ValueError("Expected a report folder")
    meta = _read(report, "studio.json")
    if meta["format"] != "ligopt-rsi-report-1" or not re.fullmatch(
        r"study[0-9]{0,3}", meta["study"]
    ):
        raise ValueError("Unexpected comparison")
    study = folder / meta["study"]
    if study.is_symlink() or not study.is_dir():
        raise ValueError("Expected local experiment folder")
    bound = {k: sha256(_file(study, k, 12_000_000)) for k in BINDINGS}
    if bound != meta["bindings"]:
        raise ValueError("Experiment changed")
    protocol = _read(study, "protocol.json")
    selection = _read(study, "selection.json")
    holdout = json.loads((study / "reserved.json").read_text())["totals"]
    policy = validate_policy(_read(report, "policy.json"))
    version = selection["selected"]
    if (
        type(version) is not int
        or not 0 <= version <= 20
        or protocol["format"] != "rsi-paired-study-2"
        or version not in protocol["arms"]
        or selection["validation_sha256"] != bound["validation.json"]
        or policy["generation"] != version
        or policy["split"] != protocol["split_sha256"]
        or selection["policy"] != policy["sha256"]
        or selection["policy_hashes"][version] != policy["sha256"]
    ):
        raise ValueError("Unbound policy or comparison")
    before = holdout["0"]["molgenbench"]
    after = holdout[str(version)]["molgenbench"]
    if before["tasks"] != after["tasks"] or not all(
        type(value) is int and 0 <= value <= after["tasks"] <= 100_000
        for value in (before["passed"], after["passed"], after["tasks"])
    ):
        raise ValueError("Invalid counts")
    hashes = meta["downloads"]
    if (
        set(hashes) != set(ARTIFACTS)
        or not all(re.fullmatch("[a-f0-9]{64}", d) for d in hashes.values())
        or hashes["policy.json"] != sha256(report / "policy.json")
    ):
        raise ValueError("Incomplete comparison manifest")
    key = hashlib.sha256(
        (folder.name + "|" + bound["selection.json"] + "|" + bound["reserved.json"]).encode()
    ).hexdigest()[:32]
    return dict(
        id=key,
        version=version,
        tasks=after["tasks"],
        passed=after["passed"],
        baseline=before["passed"],
        full_preflight=protocol.get("harness_contract") == "full-preflight-v1",
        downloads=list(ARTIFACTS),
    ), hashes


def _summary(folder, parent):
    """An optional self-contained download bound to a completed comparison."""
    directory = folder / "summary"
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("No local summary")
    raw = _file(directory, "manifest.json", 16_384).read_bytes()
    manifest = json.loads(raw)
    hashes = manifest["downloads"]
    if (
        manifest["format"] != "ligopt-rsi-summary-1"
        or manifest["study"] != sha256(_file(folder / "release", "studio.json", 1_000_000))
        or not isinstance(hashes, dict)
        or set(hashes) != set(SUMMARY_ARTIFACTS)
        or any(not re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values())
    ):
        raise ValueError("Unbound summary")
    for name in SUMMARY_ARTIFACTS:
        if not _file(directory, name, 32_000_000).stat().st_size:
            raise ValueError("Empty summary artifact")
    key = hashlib.sha256(parent["id"].encode() + raw).hexdigest()[:32]
    return dict(id=key, kind="summary", downloads=list(SUMMARY_ARTIFACTS)), hashes


def comparisons(root, key=None, name=None):
    if not root.is_dir() or root.is_symlink():
        return [] if key is None else None
    items = []
    for folder in sorted(root.glob("rsi_*"), reverse=True):
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            report = folder / "release"
            if folder.name.startswith("rsi_lineages_"):
                item, hashes = _abl1(folder)
                report = folder / "sensitivity"
            elif folder.name.startswith(("rsi_stream_", "rsi_holdout_")):
                item, hashes = _stream(folder)
            else:
                item, hashes = _load(folder)
            if key is None:
                items.append(item)
            elif item["id"] == key and name in item["downloads"]:
                if item.get("kind") == "abl1" and name == "lineages.zip":
                    return _lineage_zip(folder / "release")
                data = _file(report, name, 64_000_000).read_bytes()
                return data if hashlib.sha256(data).hexdigest() == hashes[name] else None
            # Handle optional summaries last. A missing or corrupt summary
            # cannot prevent retrieval of the original study.
            if not item.get("kind") and (folder / "summary").is_dir():
                brief, expected = _summary(folder, item)
                if key is None:
                    items.append(brief)
                elif key == brief["id"] and name in SUMMARY_ARTIFACTS:
                    data = _file(folder / "summary", name, 32_000_000).read_bytes()
                    return data if hashlib.sha256(data).hexdigest() == expected[name] else None
        except (ValueError, TypeError, OSError, KeyError, AttributeError, IndexError):
            continue
    return items if key is None else None
