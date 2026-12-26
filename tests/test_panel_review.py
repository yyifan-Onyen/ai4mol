"""A Studio review can only use a bound local panel. It never starts a new paid design."""

import threading

import pytest
import requests

from ligand_opt import glue_run, studio
from ligand_opt.harness_history import harness_history, saved_panel
from ligand_opt.utils import sha256, write_json


@pytest.fixture
def archived(tmp_path):
    (tmp_path / "design.js").touch()
    write_json(tmp_path / "datasets/crbn_yy1/prepared/inputs.json", {})
    path = tmp_path / "runs/glue_verified/panel"
    write_json(
        path / "protocol.json",
        dict(
            task=dict(task_id="crbn_7u8f_lwk", target=dict(name="CRBN")),
            method="codex",
            started_at="2026-12-24T01:00:00+00:00",
        ),
    )
    write_json(path / "codex_metadata.json", dict(model="gpt-5.4-nano", authentication="api_key"))
    write_json(path / "summary.json", dict(status="completed", tool_calls=1))
    write_json(path / "prescreen.json", [])
    (path / "tool_calls.jsonl").write_text("{}\n")
    (row,) = harness_history([tmp_path / "runs"])
    assert row["glue_panel"]
    return path, row["id"]


def test_saved_panel_has_no_file_or_link_override(tmp_path, archived):
    folder, key = archived
    root = tmp_path / "runs"
    assert saved_panel(root, key)[0] == folder
    assert not saved_panel(root, str(folder))
    assert not saved_panel(root, "a" * 32)
    source = folder / "prescreen.json"
    source.unlink()
    source.symlink_to(folder / "protocol.json")
    assert not saved_panel(root, key)


def test_explicit_panel_handoff_idempotent(tmp_path, archived, monkeypatch):
    folder, key = archived
    requested = []
    pending = threading.Event()
    finish = threading.Event()

    def plan(root, panel):
        assert root == tmp_path and panel == folder
        return {"api_requests": 0, "status": "ready"}

    def run(root, dest, progress, **options):
        requested.append(options)
        assert options == {"panel": folder}
        pending.set()
        assert finish.wait(5)
        progress("holdout", {})
        write_json(
            dest / "panel_source.json",
            dict(
                path=str(folder),
                sha256={
                    k: sha256(folder / k)
                    for k in ["summary.json", "tool_calls.jsonl", "protocol.json"]
                },
            ),
        )
        write_json(dest / "prescreen.json", [])
        artifacts = {}
        for name in ("report.html", "CRBN_YY1.pdf", "candidates.sdf", "comparison.csv"):
            (dest / name).write_text("fixture")
            artifacts[name] = sha256(dest / name)
        result = dict(status="completed", artifacts=artifacts)
        write_json(dest / "results.json", result)
        return dict(**result, output_directory=str(dest))

    monkeypatch.setattr(studio.openai_api, "api_key", lambda: pytest.fail("paid branch"))
    monkeypatch.setattr(glue_run, "run_glue", run)
    monkeypatch.setattr(glue_run, "plan_review", plan)
    headers = {"X-LigOpt-Research": "1"}
    with studio.Studio(tmp_path, tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api = f"http://127.0.0.1:{server.server_port}/api/research/harness/{key}"
            url = api + "/panel-plan"
            assert (
                requests.get(url, headers={"Sec-Fetch-Site": "cross-site"}, timeout=5).status_code
                == 403
            )
            first = requests.get(url, timeout=5).json()
            assert not requested and first["api_requests"] == 0 and first["status"] == "ready"
            launch = api + "/panel-review/" + first["panel_sha256"]
            assert requests.post(launch, timeout=5).status_code == 403
            assert (
                requests.post(
                    launch, headers=headers, json={"model": "unexpected"}, timeout=5
                ).status_code
                == 400
            )
            write_json(folder / "prescreen.json", [{"new": True}])
            assert requests.post(launch, headers=headers, timeout=5).status_code == 409
            write_json(folder / "prescreen.json", [])
            job = requests.post(launch, headers=headers, timeout=5)
            assert job.status_code == 202 and pending.wait(3)
            run_id = job.json()["id"]
            assert requests.post(launch, headers=headers, timeout=5).status_code == 409
            finish.set()
            with server.journal.changed:
                assert server.journal.changed.wait_for(
                    lambda: server.journal.read(run_id)["run"]["status"] == "completed", timeout=3
                )
            export = server.journal.export(run_id)
            meta = export["events"][0]["data"]
            assert meta["harness_id"] == key and meta["requested_model"] is None
            assert server.journal.completed_panel(key, first["panel_sha256"]) == run_id
            assert not server.journal.emit("a" * 32, "task.created", "parent", meta, kind="glue")
            for saved in [
                requests.get(url, timeout=5),
                requests.post(launch, headers=headers, timeout=5),
            ]:
                assert saved.status_code == 200 and saved.json() == dict(
                    id=run_id, api_requests=0, reused=True
                )
            root = tmp_path / "runs" / ("glue_" + run_id)
            for name in ("results.json", "prescreen.json", "comparison.csv"):
                artifact = root / name
                original = artifact.read_bytes()
                artifact.write_bytes(b"{}")
                for failed in [
                    requests.get(url, timeout=5),
                    requests.post(launch, headers=headers, timeout=5),
                ]:
                    assert failed.status_code == 409 and failed.json()["error"] == "integrity"
                artifact.write_bytes(original)
            hidden = root / "real.html"
            html = root / "report.html"
            html.rename(hidden)
            html.symlink_to(hidden)
            assert requests.get(url, timeout=5).status_code == 409
            html.unlink()
            hidden.rename(html)
            assert requests.get(url, timeout=5).json()["reused"]
            assert requested == [{"panel": folder}]
        finally:
            finish.set()
            server.shutdown()
            thread.join(timeout=3)


def test_plan_never_falls_through_to_design(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ligand_opt import cli

    monkeypatch.setattr(glue_run, "run_glue", lambda *a, **k: pytest.fail("unexpected launch"))
    monkeypatch.setattr(glue_run, "plan_review", lambda root, panel: dict(api_requests=0))
    args = SimpleNamespace(
        command="glue", plan_only=True, panel=None, output=None, data_root=tmp_path
    )
    with pytest.raises(ValueError, match="needs --panel"):
        cli.execute(args)
    args.panel = tmp_path / "panel"
    assert cli.execute(args) == {"api_requests": 0}
    args.output = tmp_path / "results"
    with pytest.raises(ValueError):
        cli.execute(args)
    assert not args.output.exists()


def test_torch_budget_is_optional_and_bounded(tmp_path):
    from ligand_opt.glue_runtime import limited_command

    python = tmp_path / "python"
    python.touch()
    for kind in ("boltz", "run_openfold"):
        cmd = [str(tmp_path / kind), "predict", "sample.yml"]
        assert limited_command(cmd, {}) == cmd
        limited = limited_command(cmd, {"LIGOPT_TORCH_MEMORY_MIB": "5120"})
        assert limited[0] == str(python) and limited[2:] == cmd
        for cap in ("0", "-1", "2.5", "abc", "999999999"):
            with pytest.raises(ValueError, match="cap"):
                limited_command(cmd, {"LIGOPT_TORCH_MEMORY_MIB": cap})
