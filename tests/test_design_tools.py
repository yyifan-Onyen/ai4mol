"""Local archive binding and the post-selection ledger, with synthetic inputs only."""

import json

import pytest

from ligand_opt.design_tools import bind_design_evidence, tool_coverage
from ligand_opt.evidence import ASSAY_TOOL, Evidence
from ligand_opt.mcp_tools import TOOL_NAMES
from ligand_opt.target_references import REFERENCE_TOOLS, identity
from ligand_opt.utils import sha256, write_json


def archives(task, root):
    task.target.pdb_id = "1IEP"
    task.target.uniprot_id = "P00520"
    refs = root / "datasets/target-references/prepared/1iep-with-confidence.json"
    sources = {source: {"status": "ok", "data": {}} for source in REFERENCE_TOOLS.values()}
    # The original 1IEP archive predates the optional public BindingDB snapshot.
    sources.pop("bindingdb")
    sources["pdb"]["data"] = {"entry_id": "1IEP", "proteins": [{"uniprot_ids": ["P00520"]}]}
    sources["uniprot"]["data"] = {"accession": "P00520"}
    sources["alphafold_db"]["data"] = {"models": []}
    write_json(
        refs,
        {
            "retrieved_at": "2026-01-01",
            "schema_version": 1,
            "target": {**identity(task), "uniprot_id": None},
            "sources": sources,
        },
    )
    assays = root / "datasets/chembl/prepared/a/split.csv"
    write_json(assays.with_name("provenance.json"), {"uniprot": "P00520", "target_id": "C1"})
    assays.write_text(
        "target_id,assay_id,compound_id,endpoint,smiles,value_nm,split\n"
        "C1,A1,D1,Ki,CCO,15,train\nC1,A2,D2,Ki,CCN,unused,test\n"
    )
    return refs, assays


def test_legacy_tutorial_keeps_original_and_only_freezes_training(task, tmp_path):
    refs, assays = archives(task, tmp_path)
    before = sha256(refs)
    bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True)
    records = Evidence(task)
    assert sha256(refs) == before == records.references["original_sha256"]
    assert records.references["target"] == identity(task)
    assert task.target.assays == assays
    assert len(records.tools) == 6
    assert [r["compound_id"] for r in records.assays["rows"]] == ["D1"]


@pytest.mark.parametrize("case", ["upload", "off", "different"])
def test_no_implicit_match_for_unverified_inputs(task, tmp_path, case):
    archives(task, tmp_path)
    if case == "off":
        task.codex.evidence_mode = "off"
    if case == "different":
        task.target.uniprot_id = "P53779"
    bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=case != "upload")
    assert task.target.assays is None and task.target.references is None


def test_receptor_and_accession_conflicts_are_not_accepted(task, tmp_path):
    refs, _ = archives(task, tmp_path)
    raw = json.loads(refs.read_text())
    raw["sources"]["uniprot"]["data"]["accession"] = "P53779"
    write_json(refs, raw)
    with pytest.raises(ValueError, match="Conflicting"):
        bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True)
    task.target.receptor_pdbqt.write_text("updated fixture")
    bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True)
    assert task.target.references is None
    with pytest.raises(ValueError, match="does not match"):
        bind_design_evidence(task, tmp_path, tmp_path, prepared=True, references=refs)


def test_multiple_matching_assay_archives_require_explicit_choice(task, tmp_path):
    _, split = archives(task, tmp_path)
    second = split.parent.parent / "b/split.csv"
    write_json(second.with_name("provenance.json"), {"uniprot": "P00520", "target_id": "C1"})
    second.write_text(split.read_text())
    with pytest.raises(ValueError, match="Multiple matching"):
        bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True)
    bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True, assays=second)
    assert task.target.assays == second
    task.codex.evidence_mode = "off"
    with pytest.raises(ValueError, match="off"):
        bind_design_evidence(task, tmp_path, tmp_path / "run", prepared=True, assays=second)


def test_counts_distinguish_retries_and_failed_tools(task):
    from types import SimpleNamespace

    session = SimpleNamespace(references={}, evidence=Evidence(task))
    available = [t for t in TOOL_NAMES if t not in REFERENCE_TOOLS and t != ASSAY_TOOL]
    result = tool_coverage(
        session,
        {
            "available": available,
            "calls": [
                {"tool": "get_history", "error": True},
                {"tool": "get_history", "error": False},
                {"tool": "inspect_pose_agreement", "error": True},
            ],
        },
    )
    assert (result["registered"], result["enabled"], result["called"], result["successful"]) == (
        18,
        10,
        2,
        1,
    )
    assert result["failed_only"] == ["inspect_pose_agreement"]
    assert result["unavailable"][ASSAY_TOOL] == "missing_train_assays"
    assert len(result["unused"]) == 8
