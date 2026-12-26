"""Only allow precomputed bounded exports from a pinned local comparison."""

import hashlib
import json
import threading
from pathlib import Path

import pytest
import requests

from ligand_opt.edit_policy import make_policy
from ligand_opt.rsi_history import ARTIFACTS, BINDINGS, comparisons
from ligand_opt.studio import Studio
from ligand_opt.utils import sha256, write_json


@pytest.fixture
def local(tmp_path):
    root = tmp_path / "runs"
    base = root / "rsi_example"
    report = base / "release"
    study = base / "study2"
    report.mkdir(parents=True)
    for k in ARTIFACTS:
        (report / k).write_text("fixture-" + k)
    policy = make_policy("5" * 64)
    write_json(report / "policy.json", policy)
    write_json(
        study / "protocol.json",
        dict(format="rsi-paired-study-2", arms=[0], split_sha256=policy["split"]),
    )
    write_json(study / "validation.json", dict(private="do not expose"))
    write_json(
        study / "reserved.json", dict(totals={"0": {"molgenbench": {"passed": 1, "tasks": 3}}})
    )
    write_json(
        study / "selection.json",
        dict(
            selected=0,
            policy=policy["sha256"],
            policy_hashes=[policy["sha256"]],
            validation_sha256=sha256(study / "validation.json"),
        ),
    )
    write_json(
        report / "studio.json",
        dict(
            format="ligopt-rsi-report-1",
            study="study2",
            bindings={k: sha256(study / k) for k in BINDINGS},
            downloads={k: sha256(report / k) for k in ARTIFACTS},
        ),
    )
    return root, report, study


def test_only_bound_comparison_artifacts(local):
    root, report, study = local
    (item,) = comparisons(root)
    key = item["id"]
    assert item["passed"] == item["baseline"] == 1 and item["tasks"] == 3
    assert "do not expose" not in json.dumps(item)
    for name in ARTIFACTS:
        assert comparisons(root, key, name) == (report / name).read_bytes()
    for name in ("studio.json", "../study2/selection.json", "tool_calls.jsonl", "secret.txt"):
        assert comparisons(root, key, name) is None
    original = (report / "report.pdf").read_bytes()
    (report / "report.pdf").write_text("different")
    assert comparisons(root, key, "report.pdf") is None
    (report / "report.pdf").unlink()
    (study / "copy").write_bytes(original)
    (report / "report.pdf").symlink_to(study / "copy")
    assert comparisons(root, key, "report.pdf") is None
    assert comparisons(root, "f" * 32, "index.html") is None


@pytest.mark.parametrize("record", BINDINGS)
def test_changed_study_disables_all_downloads(local, record):
    root, _, study = local
    (item,) = comparisons(root)
    (study / record).write_text("{}")
    assert comparisons(root) == []
    assert comparisons(root, item["id"], "index.html") is None


def test_rejects_arbitrary_study_paths_and_policy_rebinding(local):
    root, report, study = local
    raw = json.loads((report / "studio.json").read_text())
    write_json(report / "studio.json", dict(raw, study="../rsi_example/study2"))
    assert not comparisons(root)
    new = make_policy("4" * 64)
    write_json(report / "policy.json", new)
    raw["downloads"]["policy.json"] = sha256(report / "policy.json")
    write_json(report / "studio.json", raw)
    assert not comparisons(root)


def test_read_only_routes(local):
    root, report, _ = local
    web = Path(__file__).resolve().parents[1] / "ligopt-studio"
    with Studio(web, root.parent, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/research/rsi"
            response = requests.get(url, timeout=5)
            assert response.status_code == 200
            (item,) = response.json()
            path = url + "/" + item["id"] + "/"
            for name in ARTIFACTS:
                reply = requests.get(path + name, timeout=5)
                assert reply.status_code == 200
                assert reply.headers["Content-Type"] == "application/octet-stream"
                assert hashlib.sha256(reply.content).hexdigest() == sha256(report / name)
            assert requests.get(path + "studio.json", timeout=5).status_code == 404
            assert (
                requests.get(
                    path + "index.html", headers={"Sec-Fetch-Site": "cross-site"}, timeout=5
                ).status_code
                == 403
            )
        finally:
            server.shutdown()
            thread.join(5)


@pytest.fixture
def stream_record(tmp_path):
    from ligand_opt.rsi_history import STREAM_ARTIFACTS

    root = tmp_path / "runs"
    group = root / "rsi_stream_example"
    run, report = group / "run", group / "release"
    run.mkdir(parents=True)
    report.mkdir()
    for name in STREAM_ARTIFACTS:
        (report / name).write_text(name)
    protocol = dict(
        format="ligopt-stream-1", minimum=0.5, seed=2026, paired_seeds=[2027, 2028, 2029]
    )
    write_json(run / "protocol.json", protocol)
    write_json(run / "replay.json", [dict(private="local")])
    waves = {}
    for wave in range(1, 5):
        f = run / f"wave{wave}.json"
        write_json(f, dict(wave=wave))
        waves[str(wave)] = sha256(f)
    arms = {
        a: dict(tasks=36, passed=k) for k, a in enumerate(["cold", "first", "fixed", "rolling"])
    }
    totals = dict(tool_errors=0, cached_evaluations=0, api_requests=0)
    write_json(
        run / "results.json",
        dict(
            protocol=sha256(run / "protocol.json"),
            waves=waves,
            replay_sha256=sha256(run / "replay.json"),
            primary=arms,
            all_probes=arms,
            totals=totals,
        ),
    )
    write_json(
        report / "analysis.json",
        dict(
            protocol=protocol,
            totals=totals,
            comparisons={s: dict(scores=arms) for s in ["primary", "all"]},
        ),
    )
    write_json(report / "manifest.json", {p.name: sha256(p) for p in report.iterdir()})
    return root, run, report


def test_stream_is_read_only_and_never_offers_a_policy(stream_record):
    root, _, report = stream_record
    (row,) = comparisons(root)
    assert row["kind"] == "stream" and row["tasks"] == 36
    assert row["passes"] == dict(cold=0, first=1, fixed=2, rolling=3)
    assert "private" not in json.dumps(row) and "version" not in row
    assert "executions.csv" in row["downloads"] and len(row["downloads"]) == 8
    for file in row["downloads"]:
        assert comparisons(root, row["id"], file) == file.encode()
    for file in ["policy.json", "analysis.json", "manifest.json", "../run/replay.json"]:
        assert comparisons(root, row["id"], file) is None
    (report / "report.pdf").write_text("changed")
    assert comparisons(root, row["id"], "report.pdf") is None


@pytest.mark.parametrize(
    "name", ["protocol.json", "wave2.json", "wave4.json", "replay.json", "results.json"]
)
def test_incomplete_stream_drops_from_catalog(stream_record, name):
    root, run, _ = stream_record
    (row,) = comparisons(root)
    (run / name).write_text("{}")
    assert not comparisons(root)
    assert comparisons(root, row["id"], "index.html") is None


def test_stream_rejects_unbound_counts_even_after_manifest_update(stream_record):
    root, _, report = stream_record
    data = json.loads((report / "analysis.json").read_text())
    data["comparisons"]["primary"]["scores"]["rolling"]["passed"] = 20
    write_json(report / "analysis.json", data)
    manifest = json.loads((report / "manifest.json").read_text())
    manifest["analysis.json"] = sha256(report / "analysis.json")
    write_json(report / "manifest.json", manifest)
    assert not comparisons(root)


def test_stream_rejects_symlink_even_when_digest_matches(stream_record):
    root, _, report = stream_record
    entry = report / "index.html"
    target = root / "other"
    entry.rename(target)
    entry.symlink_to(target)
    assert not comparisons(root)


def test_after_stream_retest_is_separate_and_bound_to_each_policy(stream_record):
    from ligand_opt.rsi_history import ARMS

    root, run, report = stream_record
    policies = {name: str(i) * 64 for i, name in enumerate(ARMS)}
    raw = json.loads((run / "protocol.json").read_bytes())
    protocol = dict(raw, format="ligopt-unseen-1", policies=policies)
    write_json(run / "protocol.json", protocol)
    results = json.loads((run / "results.json").read_bytes())
    results["protocol"] = sha256(run / "protocol.json")
    results["totals"]["tasks"] = 132
    results["arms"] = {}
    for arm in ARMS:
        results["primary"][arm]["tasks"] = 33
        p = run / (arm + ".json")
        write_json(
            p,
            [
                dict(
                    policy=policies[arm],
                    task_id=f"case{i}",
                    target=f"target{i // 3}",
                    wave=5,
                    split="probe",
                    passed=i < results["primary"][arm]["passed"],
                )
                for i in range(33)
            ],
        )
        results["arms"][arm] = sha256(p)
    write_json(run / "results.json", results)
    write_json(
        report / "analysis.json",
        dict(
            protocol=protocol,
            totals=results["totals"],
            training=0,
            comparisons=dict(all=dict(scores=results["primary"])),
        ),
    )
    write_json(
        report / "manifest.json",
        {p.name: sha256(p) for p in report.iterdir() if p.name != "manifest.json"},
    )
    assert not comparisons(root)
    dest = root / "rsi_holdout_demo"
    run.parent.rename(dest)
    (item,) = comparisons(root)
    assert (
        item["kind"] == "holdout" and item["tasks"] == 33 and "policy.json" not in item["downloads"]
    )
    (dest / "run/first.json").write_bytes((dest / "run/fixed.json").read_bytes())
    assert not comparisons(root)


@pytest.fixture
def abl_record(tmp_path):
    from ligand_opt.rsi_history import LINEAGE_ARTIFACTS

    root = tmp_path / "runs"
    folder = root / "rsi_lineages_test"
    case = folder / "run"
    release = folder / "release"
    panel = folder / "stability"
    report = folder / "sensitivity"
    for directory in (case, release / "poses", panel, report):
        directory.mkdir(parents=True)
    for key in LINEAGE_ARTIFACTS:
        (release / key).write_bytes(key.encode())
    write_json(case / "protocol.json", dict(format="abl1-lineage-1"))
    record = sha256(case / "protocol.json")
    selected = {k: "c0027" for k in ("parents", "both", "static", "rank")}
    write_json(
        case / "lock.json",
        dict(protocol=record, **{k: dict(selected=v) for k, v in selected.items()}),
    )
    lock = sha256(case / "lock.json")
    write_json(case / "workers.json", [])
    checks = [-1, 2, 3, -1, 0.4, 0.5, 0.6]
    history = {
        k: dict(selected=v, confirmation_gains=checks, confirmed=False) for k, v in selected.items()
    }
    write_json(
        case / "results.json",
        dict(locked=lock, workers=sha256(case / "workers.json"), summary=history, api_requests=0),
    )
    source = sha256(case / "results.json")
    write_json(
        release / "analysis.json",
        dict(
            format="abl1-lineage-report-1", study=record, lock=lock, source=source, api_requests=0
        ),
    )
    write_json(release / "manifest.json", {k: sha256(release / k) for k in LINEAGE_ARTIFACTS})
    deps = {"lock.json": lock, "results.json": source}
    protocol = dict(
        format="abl1-stability-1",
        seeds=list(range(16)),
        arms=selected,
        task=dict(min_improvement=0.5),
        source=deps,
        primary_effort=4,
        efforts=[2, 4, 8],
        api_requests=0,
    )
    write_json(panel / "protocol.json", protocol)
    write_json(panel / "workers.json", [])
    summary = {"c0027": {"4": dict(total=16, valid=16, passed=11)}}
    for k in ("index.html", "report.pdf", "paired.csv", "poses.sdf", "c0027.sdf"):
        (report / k).write_text(k)
    files = {k: sha256(report / k) for k in ("paired.csv", "poses.sdf")}
    write_json(
        panel / "results.json",
        dict(
            n=96,
            comparisons=48,
            summary=summary,
            api_requests=0,
            protocol=sha256(panel / "protocol.json"),
            workers=sha256(panel / "workers.json"),
            artifacts=files,
        ),
    )
    for k in ("workers.json", "results.json", "protocol.json"):
        (report / k).write_bytes((panel / k).read_bytes())
    write_json(
        report / "analysis.json",
        dict(
            format="ligopt-abl1-stability-report-1",
            source=sha256(panel / "results.json"),
            protocol=sha256(panel / "protocol.json"),
            api_requests=0,
            primary=4,
            lock=lock,
            seeds=protocol["seeds"],
            summary=summary,
            candidates={"c0027": dict(sha256=sha256(report / "c0027.sdf"), checks=checks)},
        ),
    )
    write_json(report / "manifest.json", {p.name: sha256(p) for p in report.iterdir()})
    return root, folder


def test_sensitivity_export_is_allowlisted_and_keeps_nested_visualizer(abl_record):
    import io
    import zipfile

    from ligand_opt.rsi_history import LINEAGE_ARTIFACTS

    root, folder = abl_record
    (row,) = comparisons(root)
    assert row["kind"] == "abl1" and row["counts"] == dict(c0027=dict(passed=11, checks=4))
    assert str(root) not in json.dumps(row)
    assert comparisons(root, row["id"], "c0027.sdf") == b"c0027.sdf"
    for k in ("c0028.sdf", "../run/lock.json", "workers.json", "protocol.json", "policy.json"):
        assert comparisons(root, row["id"], k) is None
    (folder / "release/private.json").write_text("private")
    with zipfile.ZipFile(io.BytesIO(comparisons(root, row["id"], "lineages.zip"))) as z:
        assert set(z.namelist()) == {*LINEAGE_ARTIFACTS, "manifest.json"}
        assert z.testzip() is None and z.read("poses/index.html") == b"poses/index.html"
    (folder / "release/poses/index.html").write_bytes(b"changed")
    assert comparisons(root, row["id"], "lineages.zip") is None
    (folder / "sensitivity/c0027.sdf").write_text("changed")
    assert comparisons(root, row["id"], "c0027.sdf") is None


@pytest.mark.parametrize(
    "name",
    [
        "run/lock.json",
        "stability/results.json",
        "release/analysis.json",
        "sensitivity/protocol.json",
        "stability/workers.json",
    ],
)
def test_sensitivity_rejects_changed_source(abl_record, name):
    root, folder = abl_record
    (item,) = comparisons(root)
    (folder / name).write_text("{}")
    assert comparisons(root, item["id"], "index.html") is None
    assert not comparisons(root)


def test_summary_is_optional_and_never_an_edit_policy(local):
    from ligand_opt.rsi_history import SUMMARY_ARTIFACTS

    root, report, study = local
    (original,) = comparisons(root)
    folder = report.parent / "summary"
    folder.mkdir()
    for name in SUMMARY_ARTIFACTS:
        (folder / name).write_bytes(name.encode())
    meta = dict(
        format="ligopt-rsi-summary-1",
        study=sha256(report / "studio.json"),
        downloads={name: sha256(folder / name) for name in SUMMARY_ARTIFACTS},
    )
    write_json(folder / "manifest.json", meta)
    previous, brief = comparisons(root)
    assert original == previous and brief["kind"] == "summary"
    assert brief["id"] != previous["id"]
    assert set(brief["downloads"]) == set(SUMMARY_ARTIFACTS)
    key = brief["id"]
    for name in SUMMARY_ARTIFACTS:
        assert comparisons(root, key, name) == name.encode()
    for name in ["manifest.json", "policy.json", "engines.zip", "../study2/validation.json"]:
        assert comparisons(root, key, name) is None
    (folder / "index.html").write_text("modified")
    assert comparisons(root, key, "index.html") is None
    assert comparisons(root, previous["id"], "index.html") == (report / "index.html").read_bytes()
    (folder / "index.html").unlink()
    (folder / "index.html").symlink_to(study / "validation.json")
    assert comparisons(root) == [original]
    assert comparisons(root, key, "report.pdf") is None


@pytest.mark.parametrize("change", ["unbound", "extra", "missing", "link", "empty"])
def test_invalid_summary_never_suppresses_bound_reporting(local, change):
    from ligand_opt.rsi_history import SUMMARY_ARTIFACTS

    root, report, study = local
    (original,) = comparisons(root)
    folder = report.parent / "summary"
    folder.mkdir()
    for name in SUMMARY_ARTIFACTS:
        (folder / name).write_bytes(name.encode())
    manifest = dict(
        format="ligopt-rsi-summary-1",
        study=sha256(report / "studio.json"),
        downloads={name: sha256(folder / name) for name in SUMMARY_ARTIFACTS},
    )
    if change == "unbound":
        manifest["study"] = "a" * 64
    elif change == "extra":
        manifest["downloads"]["traces.zip"] = sha256(study / "validation.json")
    elif change == "missing":
        del manifest["downloads"]["pools.csv"]
    elif change == "empty":
        (folder / "structures.csv").write_bytes(b"")
    write_json(folder / "manifest.json", manifest)
    if change == "link":
        dest = folder.rename(root / "private")
        folder.symlink_to(dest)
    assert comparisons(root) == [original]
