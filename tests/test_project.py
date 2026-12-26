import json

import pytest

from ligand_opt import project
from ligand_opt.cli import execute, parser


@pytest.fixture
def brief():
    return dict(
        format="ligopt-intake-1",
        target="Study",
        question="Can we rely on the archived result?",
        pdb="1IEP",
        uniprot="P00520",
        computation_started=False,
        confirmations=[{"topic": key, "confirmed": False} for key in project.CHECKS],
    )


def test_legacy_brief_without_archive_and_no_overwrite(tmp_path, brief):
    src, out = tmp_path / "brief.json", tmp_path / "project.json"
    src.write_text(json.dumps(brief))
    args = parser().parse_args(["review-project", str(src), "--output", str(out)])
    result = execute(args)
    assert result["issues"] == ["criteria", *project.CHECKS]
    case = json.loads(out.read_text())
    assert case["report"] is None and case["brief"]["question"] == brief["question"]
    assert case["format"] == "ligopt-project-1"
    with pytest.raises(FileExistsError):
        execute(args)
    with pytest.raises(ValueError, match="requires"):
        project.review_project(src, out, assays=out)


def test_matching_checks_every_shared_id(brief):
    b = project.Brief.model_validate(brief)
    assert project.match_identity(b, {"pdb": "1iep"}) == ["pdb"]
    with pytest.raises(ValueError, match="Conflicting"):
        project.match_identity(b, {"pdb": "1IEP", "uniprot": "P53779"})
    with pytest.raises(ValueError, match="No common"):
        project.match_identity(b, {"uniprot": None, "pdb": None})


@pytest.mark.parametrize(
    "patch",
    [
        {"rights": "false"},
        {"examples": 1},
        {"target": " "},
        {"confirmations": []},
        {"objective": "other"},
        {"uniprot": "../../secret"},
        {"computation_started": 0},
    ],
)
def test_reject_bad_brief(tmp_path, brief, patch):
    src, out = tmp_path / "input.json", tmp_path / "project.json"
    src.write_text(json.dumps({**brief, **patch}))
    with pytest.raises(ValueError):
        project.review_project(src, out)
    assert not out.exists()


def test_scope_never_substitutes_new_results(brief):
    b = project.Brief.model_validate(
        {**brief, "objective": "experiment", "criteria": "Measurement"}
    )
    assert project.assess_project(b, None) == {
        "status": "external_required",
        "issues": ["external_test"],
        "matched_fields": [],
    }
    b.objective = "review"
    r = {"pdb": "1IEP", "calls": [{"error": True}], "review": None}
    assert project.assess_project(b, r)["issues"] == ["repeat_missing", "call_errors"]
    r.update(review={"passed": False}, search={"passed": True})
    assert project.assess_project(b, r)["issues"] == ["not_reproduced", "call_errors"]


def test_training_review_is_advisory_and_recomputed(tmp_path, brief, monkeypatch):
    src, out = tmp_path / "brief.json", tmp_path / "project.json"
    src.write_text(json.dumps({**brief, "criteria": "Completeness", "objective": "training"}))
    report = {
        "pdb": "1IEP",
        "dataset": {
            "counts": {"train": 1, "test": 0, "validation": 1},
            "overlaps": {"molecules": 1},
        },
    }
    monkeypatch.setattr(project, "build_report", lambda *a: report)
    (tmp_path / "summary.json").write_text("example")
    result = project.review_project(src, out, run=tmp_path)
    assert result["issues"] == [
        "incomplete_split",
        "overlap",
        "sources",
        "rights",
        "examples",
        "decision",
    ]
    case = json.loads(out.read_text())
    assert len(case["provenance"]["summary"]) == 64 and str(tmp_path) not in out.read_text()
    case["assessment"] = {"status": "anything"}
    src.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="recheck"):
        project.review_project(src, tmp_path / "again.json")
    assert (
        project.review_project(src, tmp_path / "again.json", run=tmp_path)["issues"]
        == result["issues"]
    )


def test_library_matches_by_id_and_refuses_ambiguous_archives(brief, tmp_path):
    from ligand_opt.project import find_archive

    b = project.Brief.model_validate(brief)
    for name, pdb in [("different", "4HHB"), ("expected", "1IEP"), ("duplicate", "1IEP")]:
        path = tmp_path / name
        path.mkdir()
        (path / "summary.json").write_text('{"status":"completed"}')
        (path / "protocol.json").write_text(json.dumps({"task": {"target": {"pdb_id": pdb}}}))
    with pytest.raises(ValueError, match="2 matching"):
        find_archive(tmp_path, b)
    (tmp_path / "duplicate" / "summary.json").write_text('{"status":"failed"}')
    assert find_archive(tmp_path, b) == tmp_path / "expected"
    (tmp_path / "expected" / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="1 unreadable"):
        find_archive(tmp_path, b)


def test_archive_identity_checks_protocol_conflicts():
    from ligand_opt.report import archive_identity

    with pytest.raises(ValueError, match="Conflicting"):
        archive_identity(
            {
                "task": {"target": {"pdb_id": "4HHB"}},
                "evidence": {"structure": {"entry_id": "1IEP"}},
            }
        )


def test_recheck_rejects_changed_archive_or_project(brief, tmp_path, monkeypatch):
    report = {"pdb": "1IEP", "seed": 20}
    monkeypatch.setattr(project, "build_report", lambda *a: report)
    (tmp_path / "summary.json").write_text("frozen")
    src = tmp_path / "project.json"
    src.write_text(
        json.dumps({"format": "ligopt-project-1", "brief": brief, "report": {**report, "seed": 21}})
    )
    with pytest.raises(ValueError, match="Saved report differs"):
        project.review_project(src, tmp_path / "output.json", run=tmp_path)
    src.write_text(
        json.dumps(
            {
                "format": "ligopt-project-1",
                "brief": brief,
                "report": report,
                "provenance": {"summary": "incorrect"},
            }
        )
    )
    with pytest.raises(ValueError, match="Source files differ"):
        project.review_project(src, tmp_path / "output.json", run=tmp_path)
