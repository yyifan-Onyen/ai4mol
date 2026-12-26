"""The shared report is a projection of a completed archive, never a new calculation."""

import json

import pytest

from ligand_opt.cli import execute, parser
from ligand_opt.report import audit_splits, build_report
from ligand_opt.session import MolecularSession
from ligand_opt.utils import sha256, write_json


@pytest.fixture
def archive(task, tmp_path):
    def fake_score(*args):
        pose = tmp_path / "fixture.sdf"
        pose.write_text("Mock archive fixture")
        return {"status": "ok", "score": -5.0, "pose_sdf": str(pose)}

    task.target.name = "internal-notes"
    task.target.pdb_id = "1IEP"
    task.target.assay_target_id = "T"
    task.target.assays = tmp_path / "split.csv"
    task.target.assays.write_text(
        "target_id,assay_id,compound_id,endpoint,smiles,value_nm,split\n"
        "T,A,example,Ki,CCOc1ccccc1,25,train\n"
        "T,B,other,Ki,CCN,9999,validation\n"
        "T,B,hidden,Ki,CCO,9999,test\n"
    )
    folder = tmp_path / "run"
    session = MolecularSession(task, folder, "interactive", 10, fake_score, lambda _: {})
    session.initialize()
    session.tool("search_assay_evidence", {})
    session.tool("submit_candidate", {"candidate_id": "c0000"})
    session.finish("completed", "submitted")
    return folder


def test_minimal_report_without_review(archive, tmp_path):
    output = tmp_path / "report.json"
    args = parser().parse_args(["export-report", str(archive), "--output", str(output)])
    assert execute(args)["calls"] == 2
    raw = output.read_text()
    for secret in (
        "internal-notes",
        "CCO",
        "smiles",
        str(tmp_path),
        "9999",
        "example",
        "arguments",
    ):
        assert secret not in raw
    r = json.loads(raw)
    assert r["review"] is None and r["dataset"] is None
    assert not r["search"]["passed"]
    assert r["evidence"] == {"hits": 1, "ligands": 1, "groups": 1, "train": 1}
    with pytest.raises(FileExistsError):
        execute(args)


def test_split_hash_train_identity_and_overlap(archive, task):
    path = task.target.assays
    data = build_report(archive, path)["dataset"]
    assert data["counts"] == {"train": 1, "validation": 1, "test": 1}
    # The two held-out molecules share the acyclic bucket.
    assert data["overlaps"] == {"compounds": 0, "molecules": 0, "scaffolds": 1}
    file = archive / "assay_evidence.json"
    snapshot = json.loads(file.read_text())
    snapshot["rows"][0]["value_nm"] = 100
    with pytest.raises(ValueError, match="Training rows"):
        audit_splits(path, snapshot)
    path.write_text(path.read_text().replace("9999", "100"))
    with pytest.raises(ValueError, match="frozen training source"):
        build_report(archive, path)
    write_json(file, snapshot)
    with pytest.raises(ValueError, match="checksum mismatch"):
        build_report(archive)


def test_review_cannot_be_spliced_from_another_run(archive):
    write_json(archive / "review/review.json", {"summary_sha256": "wrong"})
    with pytest.raises(ValueError, match="Review does not match"):
        build_report(archive)


def test_review_binding_and_score_consistency(archive, task):
    review = {
        "summary_sha256": sha256(archive / "summary.json"),
        "seed": 11,
        "selected_candidate_id": "c0000",
        "baseline_candidate_id": "c0000",
        "status": "completed",
        "results": {
            "c0000": {
                "score": -4.8,
                "status": "ok",
                "candidate_id": "c0000",
                "smiles": task.initial_ligand.smiles,
                "feasible": True,
                "scoring_function": "vina",
            }
        },
        "assay": {
            "candidate_id": "c0000",
            "required_improvement_kcal_mol": task.min_improvement,
            "scoring_function": "vina",
            "status": "ok",
            "initial_score": -4.8,
            "candidate_score": -4.8,
            "improvement_kcal_mol": 0.0,
            "feasible": True,
            "passes_computational_assay": False,
        },
    }
    file = archive / "review/review.json"
    write_json(file, review)
    assert build_report(archive)["review"]["passed"] is False
    review["results"]["c0000"]["scoring_function"] = "other"
    write_json(file, review)
    with pytest.raises(ValueError, match="scoring engine"):
        build_report(archive)
    review["results"]["c0000"]["scoring_function"] = "vina"
    review["assay"]["improvement_kcal_mol"] = 1.1
    write_json(file, review)
    with pytest.raises(ValueError, match="score delta"):
        build_report(archive)


def test_ledger_consistency(archive):
    file = archive / "tool_calls.jsonl"
    file.write_text(file.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="Tool ledger"):
        build_report(archive)
