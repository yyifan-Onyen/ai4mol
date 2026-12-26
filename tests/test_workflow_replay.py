import json

from ligand_opt import workflow_replay
from ligand_opt.chemistry import molecule


def test_staged_pool_precedes_docking_and_review_follows_lock(task, tmp_path, monkeypatch):
    run = tmp_path / "run"
    observed = []

    def docking(smiles, task, directory, seed):
        directory.mkdir(parents=True)
        cid = directory.name
        review = directory.parent.name == "review"
        if review:
            lock = json.loads((run / "summary.json").read_text())
            assert lock["selected_candidate_id"] == "c0001"
            assert (run / "best_ligand.sdf").is_file()
        elif cid != "c0000":
            stages = [json.loads(line)["stage"] for line in (run / "decisions.jsonl").read_text().splitlines()]
            assert stages.count("proposal") == 3
            assert "shortlist" in stages
        observed.append((review, seed))
        pose = directory / "best.sdf"
        pose.write_text("mock")
        result = {"status": "ok", "score": -7 if cid == "c0000" else -8,
                  "pose_sdf": str(pose), "contacts": {"ligand_atom_geometry": [
                      {"element": a.GetSymbol(), "ligand_atom_index": a.GetIdx()}
                      for a in molecule(smiles).GetAtoms()]}}
        (directory / "request.json").write_text(json.dumps({"smiles": smiles}))
        (directory / "docking.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(workflow_replay, "dock", docking)
    monkeypatch.setattr(workflow_replay, "pocket_context", lambda _: {})
    # Only two search slots; all three proposals must be screened before the second docking.
    result = workflow_replay.replay(task, run, "claude", 11, 2)
    assert result["status"] == "completed"
    assert result["proposals"] == 3
    assert observed == [(False, 11), (False, 11), (True, 12), (True, 12)]
    assert json.loads((run / "review/review.json").read_text())["docking_calls"] == 2
