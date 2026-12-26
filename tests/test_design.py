import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import requests
from rdkit import Chem

from ligand_opt import design, studio, target_input, workflow_replay
from ligand_opt.design_audit import export_index, trajectory_index
from ligand_opt.models import load_task
from ligand_opt.report import build_report
from ligand_opt.utils import sha256, write_json


def test_identifier_and_structure_selection():
    for raw in ("../../1IEP", "1IEP;exit", "http://localhost", "", ["1IEP"]):
        with pytest.raises(ValueError):
            target_input.validate_id(raw)
    assert target_input.validate_id(" 1iep ") == "1IEP"
    record = {
        "uniProtKBCrossReferences": [
            dict(
                database="PDB",
                id=code,
                properties=[
                    {"key": "Method", "value": kind},
                    {"key": "Resolution", "value": res},
                ],
            )
            for code, kind, res in [
                ("2ABC", "X-ray", "2.8 A"),
                ("1ABC", "X-ray", "1.6 A"),
                ("3ABC", "NMR", "1.2 A"),
                ("../A", "X-ray", "1.0 A"),
            ]
        ]
    }
    assert target_input._structures(record) == ["1ABC", "2ABC"]


def test_reject_mismatched_catalog(tmp_path, task):
    import yaml

    task.target.name = "ABC"
    file = tmp_path / "task.yaml"
    file.write_text(yaml.safe_dump(task.model_dump(mode="json")))
    meta = tmp_path / "datasets/dockstring/prepared/full_release_smoke/manifest.json"
    entry = dict(
        target="ABC",
        path=str(file),
        task_id=task.task_id,
        task_sha256=sha256(file),
        receptor_sha256=sha256(task.target.receptor_pdbqt),
        evaluation_role="development_only",
        source_split="test",
    )
    write_json(meta, {"benchmark": "dockstring", "tasks": [entry]})
    assert target_input.prepared("ABC", tmp_path) is None
    entry["source_split"] = "train"
    write_json(meta, {"benchmark": "dockstring", "tasks": [entry]})
    assert target_input.prepared("ABC", tmp_path)[0].task_id == task.task_id
    task.target.receptor_pdbqt.write_text("different")
    with pytest.raises(ValueError, match="receptor mismatch"):
        target_input.prepared("ABC", tmp_path)
    file.write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        target_input.prepared("ABC", tmp_path)


def test_no_chain_substitution_or_centroid_fallback():
    ca = "".join(
        f"ATOM  {i:5}  CA  ALA A{i:4}    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}\n" for i in range(25)
    ).encode()
    with pytest.raises(ValueError, match="trace"):
        target_input._protein(ca)
    with pytest.raises(ValueError, match="matching protein"):
        target_input._protein(ca, "P00520")
    with pytest.raises(ValueError, match="pocket|site"):
        target_input.cavity(np.array([[x, y, 1.0] for x in range(20) for y in range(20)]))


def test_local_file_does_not_fetch_or_use_pdb_id_as_preset(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("local input went online or used a prepared task")

    monkeypatch.setattr(target_input, "_fetch", forbidden)
    monkeypatch.setattr(design, "prepared", forbidden)
    with pytest.raises(ValueError, match="chain"):
        design.run_design(
            b"HEADER                                                        1IEP\n",
            tmp_path / "local",
            root=tmp_path,
        )
    assert (tmp_path / "local/input/input.pdb").exists()


def test_cached_target_requires_matching_identity_and_digest(tmp_path):
    path = tmp_path / "datasets/rcsb/raw/1iep.pdb"
    path.parent.mkdir(parents=True)
    path.write_text("replaced")
    write_json(path.with_suffix(".source.json"), {"source": "url", "sha256": "0" * 64})
    with pytest.raises(ValueError, match="verification"):
        target_input._fetch(tmp_path, "rcsb", "1iep.pdb", "url")


def test_paired_review_rejects_changed_reference(tmp_path, monkeypatch, task):
    reference = tmp_path / "reference.sdf"
    reference.write_text("original")
    task.initial_ligand.reference_sdf = reference
    protocol = {"review_plan": {"seeds": [1, 2, 3]}, "reference_sha256": sha256(reference)}
    monkeypatch.setattr(workflow_replay, "finished_run", lambda _: (task, protocol, {}))
    reference.write_text("changed")
    with pytest.raises(ValueError, match="Reference pose has changed"):
        workflow_replay.verify_submission(tmp_path, 1, 2)
    assert not (tmp_path / "review").exists()


@pytest.mark.parametrize("retain,miss", [(False, True), (True, False), (False, False)])
def test_single_input_full_run_and_repeats(tmp_path, monkeypatch, task, retain, miss):
    def prepared(identifier, root):
        assert identifier == "1IEP"
        task.target.pdb_id = identifier
        return task, {"name": "1IEP", "site": "reference", "seed_source": "reference"}

    def fake_dock(smiles, task, path, seed):
        path.mkdir(parents=True)
        baseline = path.name == "c0000"
        bad = retain or (miss and path.parent.name == "trial_2")
        score = -7 if baseline else (-6 if bad else -8)
        mol = Chem.MolFromSmiles(smiles)
        pose = path / "best.sdf"
        pose.write_text(Chem.MolToMolBlock(mol))
        geometry = [
            {
                "element": a.GetSymbol(),
                "ligand_atom_index": a.GetIdx(),
                "nearest_distance_angstrom": 4,
            }
            for a in mol.GetAtoms()
        ]
        result = dict(
            status="ok",
            pose_sdf=str(pose),
            score=score,
            scoring_function="vina",
            contacts={"ligand_atom_geometry": geometry},
        )
        write_json(
            path / "request.json",
            {"smiles": smiles, "seed": seed + 1, "task": task.model_dump(mode="json")},
        )
        write_json(path / "docking.json", result)
        return result

    monkeypatch.setattr(design, "prepared", prepared)
    monkeypatch.setattr(design, "pocket_context", lambda _: {"residues_in_box": ["A:MET1"]})
    monkeypatch.setattr(design, "dock", fake_dock)
    monkeypatch.setattr(workflow_replay, "dock", fake_dock)
    stages = []
    folder = tmp_path / "design"
    result = design.run_design(
        "1iep", folder, root=tmp_path, progress=stages.append, search_dockings=2, strategy="guided"
    )
    assert stages == ["resolve", "structure", "site", "search", "review", "report", "completed"]
    assert result["total_dockings"] == (5 if retain else 8)
    report = result["report"]
    assert report == build_report(folder / "run")
    passed = not (retain or miss)
    assert report["search"]["passed"] is not retain
    assert report["review"]["passed"] is passed
    assert report["review"]["exhaustiveness"] == 2
    assert [t["seed"] for t in report["review"]["trials"]] == [2027, 2028, 2029]
    assert [t["passed"] for t in report["review"]["trials"]] == [not retain, passed, not retain]
    assert report["review"]["seed"] == (2028 if miss else 2027)
    assert report["calls"][-1]["tool"] == "submit_candidate"
    assert "smiles" not in (folder / "report.json").read_text()
    assert load_task(folder / "task.yaml").target.pdb_id == "1IEP"
    assert (folder / "run/trajectory.jsonl").is_file()
    index = json.loads((folder / "trajectory_index.json").read_text())
    assert index["search_passed"] is not retain
    assert index["repeats_passed"] == (0 if retain else 3 - int(miss))
    assert index["all_score_checks_passed"] is passed
    assert index["training_label"] is None and index["actor"] == "local_policy"
    assert index["candidate_events"] >= index["candidate_count"]
    exported = tmp_path / "index.jsonl"
    with pytest.raises(ValueError, match="Duplicate design"):
        export_index([folder, folder], exported)
    assert not exported.exists()
    export_index([folder], exported)
    assert json.loads(exported.read_text()) == index
    trace = folder / "run/trajectory.jsonl"
    original_trace = trace.read_bytes()
    trace.write_bytes(original_trace + original_trace.splitlines(keepends=True)[-1])
    with pytest.raises(ValueError, match="Archived trajectory index"):
        trajectory_index(folder)
    trace.write_bytes(original_trace)
    with pytest.raises(ValueError, match="empty"):
        design.run_design("1iep", folder)
    run = folder / "run"
    manifest = run / "review/review.json"
    saved = json.loads(manifest.read_text())
    assert saved["docking_calls"] == (3 if retain else 6)
    worker = run / "review/trial_2/c0000/request.json"
    original = json.loads(worker.read_text())
    write_json(worker, {**original, "seed": 2026})
    with pytest.raises(ValueError, match="Worker record"):
        build_report(run)
    write_json(worker, original)
    write_json(manifest, {**saved, "trials": saved["trials"][:2]})
    with pytest.raises(ValueError, match="Incomplete"):
        build_report(run)
    write_json(manifest, {**saved, "trials": saved["trials"][::-1]})
    if not retain:
        with pytest.raises(ValueError, match="checksum"):
            build_report(run)
    write_json(manifest, saved)
    second = run / "review/trial_2/review.json"
    write_json(second, {**json.loads(second.read_text()), "exhaustiveness": 4})
    saved["trials"][1] = sha256(second)
    write_json(manifest, saved)
    with pytest.raises(ValueError, match="effort"):
        build_report(run)
    manifest.unlink()
    with pytest.raises(ValueError, match="Missing paired"):
        build_report(run)


@pytest.mark.parametrize("mode", ["wide", "iterative"])
def test_studio_job_is_local_scoped_and_reopenable(tmp_path, monkeypatch, mode):
    web = tmp_path / "web"
    web.mkdir()
    (web / "design.js").write_text("export {}")
    wait = threading.Event()

    def worker(target, folder, root, progress, strategy="funnel"):
        assert target == "1IEP"
        assert strategy == ("iterative" if mode == "iterative" else "funnel")
        progress("search")
        assert wait.wait(5)
        write_json(folder / "design.json", {"fake": True})

    monkeypatch.setattr(studio, "run_design", worker)
    headers = {"X-LigOpt-Design": "1"}
    if mode == "iterative":
        headers["X-LigOpt-Search"] = mode
    with studio.Studio(web, tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = "http://127.0.0.1:" + str(server.server_port)
            endpoint = base + "/api/design"
            assert requests.get(base + "/.env", timeout=3).status_code == 404
            assert requests.get(base + "/.git/config", timeout=3).status_code == 404
            assert (
                requests.get(endpoint, headers={"Host": "example.org"}, timeout=3).status_code
                == 403
            )
            payload = {"target": "1IEP"}
            assert (
                requests.post(
                    endpoint,
                    json=payload,
                    headers={**headers, "X-LigOpt-Search": "unknown"},
                    timeout=3,
                ).status_code
                == 400
            )
            assert requests.post(endpoint, json=payload, timeout=3).status_code == 403
            r = requests.post(
                endpoint,
                json=payload,
                headers={**headers, "Origin": "https://example.org"},
                timeout=3,
            )
            assert r.status_code == 403
            for invalid in [{"target": "/tmp/input.pdb"}, {"target": "1IEP", "method": "codex"}]:
                assert (
                    requests.post(endpoint, json=invalid, headers=headers, timeout=3).status_code
                    == 400
                )
            response = requests.post(endpoint, json=payload, headers=headers, timeout=3)
            assert response.status_code == 202
            key = response.json()["id"]
            assert (
                requests.post(endpoint, json=payload, headers=headers, timeout=3).status_code == 409
            )
            wait.set()
            for _ in range(100):
                state = requests.get(endpoint + "/" + key, timeout=3).json()
                if state["status"] == "completed":
                    break
                time.sleep(0.02)
            assert state["result"] == {"fake": True}
        finally:
            wait.set()
            server.shutdown()
            thread.join()
    with studio.Studio(web, tmp_path, 0) as new:
        assert new.status(key)["result"] == state["result"]
        assert new.status("../invalid") is None


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("RUN_DOCKING_TESTS") != "1", reason="Set RUN_DOCKING_TESTS=1")
def test_unlabelled_protein_only_vina(tmp_path):
    raw = Path(__file__).resolve().parents[1] / "data/demo/1iep_receptorH.pdb"
    if not raw.exists():
        pytest.skip("Run ligopt fetch-demo first")
    data = b"\n".join(
        line
        for line in raw.read_bytes().splitlines()
        if line.startswith(b"ATOM  ") and line[76:78].strip() != b"H"
    )
    result = design.run_design(data, tmp_path / "blind", root=tmp_path, search_dockings=2)
    assert result["source"]["site"] == "estimated"
    diagnostic = result["source"]["localization"]
    assert diagnostic["centers"][0] == result["source"]["pocket"]["center"]
    assert np.isclose(
        diagnostic["separation"],
        np.linalg.norm(np.asarray(diagnostic["centers"][0]) - diagnostic["alternative_center"]),
    )
    assert len(result["report"]["review"]["trials"]) == 3
    assert len(result["source"]["screen"]) == 4
    assert result["report"]["pdb"] is None
    assert result["report"]["review"]
    assert len(result["candidates"]) > 1
    assert "V2000" in result["candidates"][0]["sdf"]
    assert result["backbone"].startswith("ATOM")
    funnel = result["report"]["funnel"]
    assert result["total_dockings"] == 6 + result["review_dockings"] + funnel["selection_dockings"]


def test_geometric_alternative_never_replaces_primary(monkeypatch):
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [14.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    volume = np.array([12, 14, 18, 10])
    depth = np.array([11, 10, 9, 7])
    monkeypatch.setattr(target_input, "_cavity_samples", lambda _: (points, volume, depth))
    # The density estimate prefers the first cloud, the original peak the second one.
    assert target_input.cavity(points).tolist() == [14.0, 0.0, 0.0]
    assert target_input.cavity_candidates(points, "density9")[0].tolist() == [0.5, 0.0, 0.0]
    monkeypatch.setattr(target_input, "receptor_atoms", lambda _: (points, []))
    pocket, info = target_input.site(None, "A", {})
    assert list(pocket.center) == [14.0, 0.0, 0.0]
    assert info["localization"]["separation"] == 13.5
    with pytest.raises(ValueError, match="Unknown pocket"):
        target_input.cavity_candidates(points, "other")
