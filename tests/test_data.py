import pytest

from ligand_opt.data import (
    ASSAY_FIELDS,
    curate_assays,
    evaluate_ranking,
    read_csv,
    split_assays,
    write_csv,
)


def row(compound="A", smiles="CCO", endpoint="Kd", value="1", unit="uM", split="test"):
    return dict(
        target_id="T",
        assay_id="assay1",
        compound_id=compound,
        smiles=smiles,
        endpoint=endpoint,
        value=value,
        unit=unit,
        relation="=",
        split=split,
    )


def test_units_replicates_and_endpoints_are_handled_without_pooling(tmp_path):
    source, output = tmp_path / "raw.csv", tmp_path / "clean.csv"
    write_csv(
        source, [row(), row(value="3000", unit="nM"), row(endpoint="IC50", value="2")], ASSAY_FIELDS
    )
    report = curate_assays(source, output)
    clean = read_csv(output)
    assert report["clean_rows"] == 2
    kd = next(r for r in clean if r["endpoint"] == "Kd")
    assert float(kd["value_nm"]) == 2000
    assert int(kd["replicate_count"]) == 2
    assert float(kd["min_nm"]) == 1000


def test_censored_and_invalid_measurements_are_audited(tmp_path):
    rows = [row(), {**row(), "relation": ">"}, row(value="nan"), row(unit="unknown")]
    source, output = tmp_path / "raw.csv", tmp_path / "clean.csv"
    write_csv(source, rows, ASSAY_FIELDS)
    report = curate_assays(source, output)
    assert report["clean_rows"] == 1
    assert report["rejected_rows"] == 3
    assert len(read_csv(output.with_suffix(".rejected.csv"))) == 3


def test_identical_ligand_cannot_appear_across_train_test_splits(tmp_path):
    source = tmp_path / "raw.csv"
    write_csv(
        source, [row(split="train"), row(compound="B", smiles="OCC", split="test")], ASSAY_FIELDS
    )
    with pytest.raises(ValueError, match="across splits"):
        curate_assays(source, tmp_path / "clean.csv")


def test_retrospective_ranking_uses_score_direction_and_reports_missing_coverage(tmp_path):
    source, clean = tmp_path / "raw.csv", tmp_path / "clean.csv"
    write_csv(
        source,
        [
            row(value="1000", unit="nM"),
            row(compound="B", smiles="CCCO", value="100", unit="nM"),
            row(compound="C", smiles="CCCCO", value="10", unit="nM"),
        ],
        ASSAY_FIELDS,
    )
    curate_assays(source, clean)
    scores = tmp_path / "scores.csv"
    write_csv(
        scores,
        [
            dict(
                target_id="T", assay_id="assay1", compound_id="A", endpoint="Kd", docking_score=-5
            ),
            dict(
                target_id="T", assay_id="assay1", compound_id="B", endpoint="Kd", docking_score=-7
            ),
            dict(
                target_id="T", assay_id="assay1", compound_id="C", endpoint="Kd", docking_score=""
            ),
        ],
        ["target_id", "assay_id", "compound_id", "endpoint", "docking_score"],
    )
    report = evaluate_ranking(clean, scores, tmp_path / "report.json", "test")
    assert report["matched_rows"] == 2
    assert report["coverage"] == pytest.approx(2 / 3)
    assert report["groups"][0]["pairwise_accuracy"] == 1
    assert report["groups"][0]["spearman"] is None


def test_scaffold_splits_keep_related_ligands_together_and_are_reproducible(tmp_path):
    structures = ["c1ccccc1", "Oc1ccccc1", "C1CCCCC1", "c1ccncc1", "c1ccsc1"]
    source, clean = tmp_path / "raw.csv", tmp_path / "clean.csv"
    write_csv(
        source,
        [
            row(compound=str(i), smiles=smiles, split="unassigned")
            for i, smiles in enumerate(structures)
        ],
        ASSAY_FIELDS,
    )
    curate_assays(source, clean)
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    split_assays(clean, first, "scaffold", 13)
    split_assays(clean, second, "scaffold", 13)
    rows = read_csv(first)
    assert first.read_text() == second.read_text()
    assert rows[0]["split"] == rows[1]["split"]
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="already"):
        split_assays(first, tmp_path / "third.csv", "scaffold", 13)
