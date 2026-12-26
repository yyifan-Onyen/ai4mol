"""Local-only experimental handoff, archive binding and guarded continuation."""

import base64
import csv
import io
import json
import threading

import pytest
import requests

from ligand_opt import experimental
from ligand_opt.models import load_task
from ligand_opt.session import MolecularSession
from ligand_opt.studio import Studio
from ligand_opt.utils import sha256

HEADERS = {"X-LigOpt-Experiment": "1"}
PLAN = dict(action="plan", assay_id="TEST-1", endpoint="Ki", pairs=2, min_fold=2, simulated=True)


@pytest.fixture
def local(task, tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "design.js").touch()
    run = tmp_path / "runs" / "fixture"
    task.target.pdb_id = "1IEP"

    def score(smiles, task, path, seed):
        pose = tmp_path / "test.sdf"
        pose.write_text("fixture")
        return dict(status="ok", score=-5.0 if path.name == "c0000" else -7.0, pose_sdf=str(pose))

    session = MolecularSession(task, run, "interactive", 10, score, lambda _: {})
    session.initialize()
    session.tool(
        "edit_ligand",
        {
            "parent_id": "c0000",
            "edits": [
                dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="fixture")
            ],
        },
    )
    session.tool("evaluate_candidate", {"candidate_id": "c0001"})
    session.tool("submit_candidate", {"candidate_id": "c0001"})
    session.finish("completed", "submitted")
    with Studio(web, tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/api/experiments"
            rows = requests.get(base, headers=HEADERS, timeout=5).json()["runs"]
            assert len(rows) == 1
            yield server, base + "/" + rows[0]["id"], run
        finally:
            server.shutdown()
            thread.join()


def post(url, body, code=201):
    r = requests.post(url, headers=HEADERS, json=body, timeout=5)
    assert r.status_code == code, r.text
    return r.json()


def encoded(raw):
    return base64.b64encode(raw).decode()


def submission(url, plan, cutoff="10", qc="pass"):
    response = requests.get(
        url + "/" + plan["id"] + "/measurements.csv", headers=HEADERS, timeout=5
    )
    assert response.status_code == 200
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == 4 and all(r["plan_sha256"] == plan["plan_sha256"] for r in rows)
    for no, row in enumerate(rows):
        row.update(qc="pass", sample_id=f"sample-{no}", value_nM="20" if no % 2 == 0 else "10")
    rows[-1].update(qc=qc, value_nM=cutoff)
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, fieldnames=experimental.FIELDS)
    w.writeheader()
    w.writerows(rows)
    return dict(
        action="review",
        plan=plan["id"],
        digest=plan["plan_sha256"],
        csv=encoded(buffer.getvalue().encode()),
        source=encoded(b"Synthetic source file"),
    )


def next_request(report):
    return dict(
        action="next",
        plan=report["id"],
        digest=report["plan_sha256"],
        report=report["report_sha256"],
        mode="guided",
    )


@pytest.mark.parametrize("value,parent", [("10", "c0001"), ("11", "c0000")])
def test_roundtrip_and_integrity(local, monkeypatch, value, parent):
    server, url, run = local
    original = sha256(run / "summary.json")
    plan = post(url, PLAN)
    body = submission(url, plan, value)
    report = post(url, body)
    assert report["simulated"] and report["next_parent"] == parent
    assert "source" not in report and "run" not in report
    assert not json.loads((run / "summary.json").read_text())["experimentally_validated"]
    assert sha256(run / "summary.json") == original
    post(url, body, 409)
    call = []
    monkeypatch.setattr(
        server, "start_design", lambda target, mode: call.append(target) or "a" * 32
    )
    request = next_request(report)
    post(url, {**request, "report": "0" * 64}, 409)
    post(url, {**request, "mode": "codex"}, 400)
    assert not call
    post(url, request, 202)
    assert call[0].seed == 15 and call[0].simulated
    assert call[0].task.initial_ligand.smiles == plan["compounds"][parent]
    assert "SIMULATED_FEEDBACK" in call[0].task.provenance
    monkeypatch.setattr(server, "status", lambda key: {"status": "completed"})
    assert post(url, request, 200)["id"] == "a" * 32 and len(call) == 1
    state = requests.get(url, headers=HEADERS, timeout=5).json()
    assert state["plans"][0]["next"] == "a" * 32
    folder = server.root / "runs/paired-feedback" / state["id"] / plan["id"]
    assert load_task(folder / "review/next_task.yaml") == call[0].task
    (folder / "source.bin").write_bytes(b"substituted source")
    post(url, request, 400)
    assert requests.get(url, headers=HEADERS, timeout=5).json()["plans"][0]["status"] == "invalid"


def test_reject_invalid_feedback_and_block_qc(local):
    server, url, run = local
    plan = post(url, PLAN)
    body = submission(url, plan, "", "fail")
    post(url, {**body, "source": body["csv"]}, 400)
    post(url, {**body, "csv": encoded(b"unrelated dataset")}, 400)
    post(url, {**body, "digest": "0" * 64}, 409)
    report = post(url, body)
    assert report["status"] == "inconclusive" and report["failed_samples"] == ["sample-3"]
    assert not report["next_parent"] and "next_task_sha256" not in report
    assert post(url, next_request(report), 409)["error"] == "qc"
    assert not server.active


def test_loopback_experiment_guard(local):
    _, url, _ = local
    assert requests.get(url, timeout=5).status_code == 403
    assert (
        requests.post(
            url, json=PLAN, headers={**HEADERS, "Origin": "https://example.org"}, timeout=5
        ).status_code
        == 403
    )
    assert requests.post(url, json=PLAN, timeout=5).status_code == 403
    for field, value in [
        ("pairs", True),
        ("simulated", "false"),
        ("pairs", 0),
        ("assay_id", "=2+2"),
        ("run", "/tmp/injected"),
        ("min_fold", 1),
        ("endpoint", "other"),
    ]:
        post(url, {**PLAN, field: value}, 400)
    post(url, {"action": "next", "plan": "../not-a-plan"}, 400)


def test_decimal_cutoff_and_simulation_lineage(local):
    server, url, run = local
    plan = post(url, {**PLAN, "min_fold": 3})
    data = submission(url, plan)
    raw = (
        base64.b64decode(data["csv"])
        .replace(b",20,pass", b",0.3,pass")
        .replace(b",10,pass", b",0.1,pass")
    )
    result = post(url, {**data, "csv": encoded(raw)})
    assert result["status"] == "threshold_met"
    assert result["paired_folds"] == [3.0, 3.0]
    protocol = run / "protocol.json"
    original = json.loads(protocol.read_text())
    original["task"]["provenance"] += " | SIMULATED_FEEDBACK"
    protocol.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Simulated lineage"):
        experimental.prepare(run, server.root / "plan", "T", "IC50", 2, 3)


def test_browser_and_cli_produce_identical_templates(local):
    server, url, run = local
    plan = post(url, PLAN)
    cli = server.root / "cli"
    other = experimental.prepare(run, cli, "TEST-1", "Ki", 2, 2.0, simulated=True)
    assert plan["plan_sha256"] == other["plan_sha256"]
    download = requests.get(
        url + "/" + plan["id"] + "/measurements.csv", headers=HEADERS, timeout=5
    )
    assert download.content == (cli / "measurements.csv").read_bytes()


@pytest.fixture
def ternary(local):
    from ligand_opt.utils import write_json

    server, url, _ = local
    key = "a" * 32
    run = server.root / "runs" / ("glue_" + key)
    write_json(run / "inputs.json", dict(smiles="CC", sequences={"A": "A" * 374, "T": "G" * 414}))
    write_json(
        run / "protocol.json", dict(version="crbn-yy1-2", input_hash=sha256(run / "inputs.json"))
    )
    review = dict(recommended="c0001", priority=["c0001", "c0008"], context="fixture")
    write_json(run / "review.json", review)
    (run / "comparison.csv").write_text("fixture")
    result = dict(
        status="completed",
        protocol="crbn-yy1-2",
        review=review,
        execution="fixture",
        artifacts={name: sha256(run / name) for name in ("review.json", "comparison.csv")},
        binary_submitted="c0003",
        candidates=[
            dict(candidate_id="c0000", name="LWK", smiles="CC", passed=False),
            dict(
                candidate_id="c0003",
                name="Me@24",
                smiles="CCC",
                passed=True,
                holdout=3,
                openfold3=2,
                local=4,
                rank=3,
            ),
            dict(
                candidate_id="c0008",
                name="CN@24",
                smiles="CCC#N",
                passed=True,
                holdout=3,
                openfold3=3,
                local=3,
                rank=2,
            ),
            dict(
                candidate_id="c0001",
                name="F@25",
                smiles="CCF",
                passed=True,
                holdout=3,
                openfold3=5,
                local=6,
                rank=4,
            ),
        ],
    )
    write_json(run / "results.json", result)
    server.journal.emit(key, "task.created", "parent", {"question": "CRBN–X–YY1"}, kind="glue")
    server.journal.emit(key, "task.completed", "report", result, status="completed")
    url = url.rsplit("/", 1)[0] + "/" + key
    info = requests.get(url, headers=HEADERS, timeout=5).json()
    assert info["ternary"] and info["candidate"] == "c0001"
    return url, run


TRI = dict(
    action="plan",
    candidate="c0001",
    assay_id="TEST",
    time_s=600,
    pairs=2,
    min_pct=60,
    margin_pp=12.5,
    simulated=True,
)


def triplet(url, plan, x="60", apo="0", lwk="47.5", qc="pass", drop=False):
    path = url + "/" + plan["id"] + "/measurements.csv"
    rows = list(csv.DictReader(io.StringIO(requests.get(path, headers=HEADERS, timeout=5).text)))
    assert [r["candidate_id"] for r in rows] == ["apo", "c0000", plan["candidate"]] * 2
    assert all(r["time_s"] == "600" and "value_nM" not in r for r in rows)
    for n, row in enumerate(rows):
        row.update(value_pct=["0", "4", "80", apo, lwk, x][n], sample_id=str(n), qc="pass")
    rows[0]["qc"] = qc
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows[1:] if drop else rows)
    return dict(
        action="review",
        plan=plan["id"],
        digest=plan["plan_sha256"],
        csv=encoded(out.getvalue().encode()),
        source=encoded(b"synthetic instrument record"),
    )


@pytest.mark.parametrize(
    "settings,status,next_id",
    [
        ({}, "threshold_met", "c0001"),
        ({"lwk": "47.5001"}, "threshold_not_met", "c0008"),
        ({"apo": "48"}, "threshold_not_met", "c0008"),
        ({"x": "59", "lwk": "0"}, "threshold_not_met", "c0008"),
        ({"qc": "fail"}, "inconclusive", None),
    ],
)
def test_ternary_feedback(ternary, settings, status, next_id):
    url, run = ternary
    original = sha256(run / "results.json")
    plan = post(url, TRI)
    assert plan["compounds"] == {"apo": "", "c0000": "CC", "c0001": "CCF"}
    body = triplet(url, plan, **settings)
    report = post(url, body)
    assert report["status"] == status and report["next_candidate"] == next_id
    assert report["simulated"] and "next_task_sha256" not in report
    post(url, body, 409)
    post(url, next_request(report), 400)
    follow = dict(
        action="repeat",
        plan=report["id"],
        digest=report["plan_sha256"],
        report=report["report_sha256"],
    )
    if next_id:
        child = post(url, follow)
        assert child["previous"]["id"] == plan["id"] and child["candidate"] == next_id
        assert all(child[k] == v for k, v in TRI.items() if k not in {"action", "candidate"})
        assert post(url, follow, 200)["id"] == child["id"]
        if next_id == "c0008":
            assert post(url, triplet(url, child, x="2"))["next_candidate"] is None
        (run.parent / "paired-feedback" / run.name[5:] / plan["id"] / "source.bin").write_bytes(
            b"changed"
        )
        assert all(
            p["status"] == "invalid"
            for p in requests.get(url, headers=HEADERS, timeout=5).json()["plans"]
        )
    else:
        post(url, follow, 409)
    assert sha256(run / "results.json") == original


def test_ternary_guardrails(ternary):
    url, run = ternary
    post(url, PLAN, 400)
    for override in (
        dict(candidate="c0003"),
        dict(time_s=0),
        dict(margin_pp=0),
        dict(min_pct=101),
        dict(simulated=1),
    ):
        post(url, {**TRI, **override}, 400)
    plan = post(url, TRI)
    for kwargs in (dict(drop=True), dict(x="101"), dict(lwk="-1"), dict(apo="NaN")):
        post(url, triplet(url, plan, **kwargs), 400)
    body = triplet(url, plan)
    changed = base64.b64decode(body["csv"]).replace(b",CCF,", b",CCC,")
    post(url, {**body, "csv": encoded(changed)}, 400)
    (run / "comparison.csv").write_text("changed")
    post(url, body, 400)


def test_control_summary_matches_screen_and_distinguishes_apo(tmp_path):
    from ligand_opt.glue_feedback import challenge_counts

    (tmp_path / "results.json").write_text("fixture")
    lead = dict(name="F@25", smiles="CCF", site=25)
    screen = dict(candidate="c0001", options=[lead], parent="CC")
    trio = [
        lead,
        dict(name="LWK", smiles="CC", site=None),
        dict(name="apo", smiles=None, site=None),
    ]
    challenge = dict(
        protocol=dict(
            reference=sha256(tmp_path / "results.json"),
            reference_id="c0001",
            conditions=trio,
            templates=False,
            pocket_constraints=False,
            models_per_condition=3,
            seed=613,
        ),
        conditions={
            item["name"]: dict(
                samples=[
                    dict(
                        sha256=str(n),
                        zf2_contact=n != 0,
                        geometry_ok=n != 2,
                        yy1_4A=[327] if n else [],
                    )
                    for n in range(3)
                ]
            )
            for item in trio
        },
    )
    result = challenge_counts(tmp_path, screen, challenge)
    assert result["x"] == result["parent"] == dict(zf2=2, bridges=1)
    assert result["apo"] == dict(zf2=2)
    challenge["protocol"]["pocket_constraints"] = True
    with pytest.raises(ValueError):
        challenge_counts(tmp_path, screen, challenge)


def test_agent_reads_only_bound_reviewed_assays(local):
    """Exercise both archive labels in a temporary fixture, without production lab records."""
    from ligand_opt.glue_feedback import measurement_history
    from ligand_opt.utils import write_json

    server, url, _ = local
    key = "f" * 32
    run = server.root / "runs" / ("glue_" + key)
    write_json(run / "inputs.json", dict(smiles="CC", sequences={"A": "A" * 374, "T": "G" * 414}))
    version = "ligopt-agent-1"
    write_json(
        run / "protocol.json",
        dict(version=version, scope="task", input_hash=sha256(run / "inputs.json")),
    )
    review = dict(recommended="c0001", priority=["c0001"], context="fixture")
    write_json(run / "review.json", review)
    for name in ("comparison.csv", "c0001.sdf", "c0001.cif"):
        (run / name).write_text("fixture")
    candidates = [
        dict(candidate_id="c0000", name="LWK", smiles="CC"),
        dict(candidate_id="c0001", name="F@25", smiles="CCF", structure={"model": "fixture"}),
    ]
    result = dict(
        status="completed",
        protocol=version,
        review=review,
        execution="fixture",
        candidates=candidates,
        artifacts={
            name: sha256(run / name)
            for name in ("review.json", "comparison.csv", "c0001.sdf", "c0001.cif")
        },
        rounds=[
            dict(
                episode_id="abc",
                priority=["c0001"],
                candidates=candidates,
                status="completed",
                actions_log=[dict(tool="submit_candidate", choice="c0001")],
                observations=[],
            )
        ],
    )
    write_json(run / "results.json", result)
    server.journal.emit(key, "task.created", "parent", {"question": "test"}, kind="glue")
    server.journal.emit(key, "task.completed", "report", result, status="completed")
    url = url.rsplit("/", 1)[0] + "/" + key
    snapshot = dict(episode_ids=["abc"], scope="task")
    for simulated, qc in [(True, "pass"), (False, "fail"), (False, "pass")]:
        plan = post(url, dict(TRI, simulated=simulated))
        post(url, triplet(url, plan, qc=qc, x="55"))
        found = measurement_history(run.parent, snapshot)
        if simulated or qc == "fail":
            assert not found
    assert len(found) == 1 and found[0]["status"] == "threshold_not_met" and found[0]["passed"] == 1
    assert not measurement_history(run.parent, dict(snapshot, scope="unrelated"))
    assert not measurement_history(run.parent, dict(snapshot, episode_ids=["other"]))
    (run.parent / "paired-feedback" / key / plan["id"] / "source.bin").write_bytes(b"changed")
    assert not measurement_history(run.parent, snapshot)
