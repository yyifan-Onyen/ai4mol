from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import learn_rsi_lineages

    return learn_rsi_lineages


def observation(smiles, score, wave=0):
    return dict(
        parent_smiles="c1ccccc1",
        cid=smiles,
        smiles=smiles,
        gains=[score, score],
        wave=wave,
        depth=0,
    )


def test_ranker_discards_missing_pairs_without_mixing_in_post_lock_ratings(study):
    examples = [observation("Cc1ccccc1", 0.7), observation("Fc1ccccc1", -0.3)]
    first = study.Ranker(examples)
    queries = [{k: v for k, v in e.items() if k != "gains"} for e in examples]
    pred = first.score(queries)
    assert pred[0]["estimate"] > pred[1]["estimate"]
    assert np.linalg.norm(study.vector(examples[0])) == pytest.approx(1)
    augmented = [dict(row, trial1=-200, confirmed=True, effort4=2) for row in examples]
    assert study.Ranker(augmented).state == first.state
    missing = study.Ranker([*augmented, dict(examples[0], gains=[3.5, None])])
    assert missing.score(queries) == pred and missing.state["labelled"] == 2
    assert missing.state["n"] == 3
    with pytest.raises(ValueError, match="duplicated"):
        study.Ranker(examples * 2)
    for gains in [[0.3, np.nan], [np.inf, 1], [-1, 2, 3], [2]]:
        with pytest.raises(ValueError):
            study.Ranker([dict(examples[1], gains=gains)])
    with pytest.raises(ValueError, match="No fingerprint"):
        study.vector(observation("c1ccccc1", 0))


def test_reselection_keeps_four_leaders_and_two_generation_slots(study):
    prior = [observation(str(n), -n) for n in range(8)]
    past = [
        observation("novel", 1, 1),
        observation("last", -50, 2),
        observation("missing", None, 2),
        observation("other", -42, 2),
    ]
    assert study.parents(prior, past, False) == prior[:6]
    picked = study.parents(prior, past, True)
    assert [r["smiles"] for r in picked] == ["novel", "0", "1", "2", "other", "last"]
    # If the latest wave has only unmeasured actions, refill from eligible archive entries.
    assert study.parents(prior, [past[2]], True) == prior[:6]
    with pytest.raises(ValueError, match="Not enough"):
        study.parents(prior[:4], [], True)


def test_diversity_and_novelty_share_no_hidden_score(study):
    options = [
        dict(smiles=smiles, estimate=mean, novelty=n, edit={"atom_index": i})
        for smiles, i, mean, n in [
            ("F", 2, 0.5, 0),
            ("C", 2, 0.47, 0),
            ("Cl", 3, 0.44, 0),
            ("N", 4, 0.2, 1),
        ]
    ]
    picks = study.choose(options)
    assert [p["smiles"] for p in picks] == ["F", "Cl", "N"]
    assert [p["probe"] for p in picks] == [False, False, True]
    assert picks == study.choose(options[::-1])
    assert all("rank" not in x for x in options)
    with pytest.raises(ValueError, match="Insufficient"):
        study.choose(options[:2])


def test_wave_plan_rejects_future_history_and_different_first_exposures(study, monkeypatch):
    with pytest.raises(ValueError, match="wave boundary"):
        study.plan_wave(None, [], set(), {"both": [dict(wave=2)] * 18}, 2)
    monkeypatch.setattr(study, "propose", lambda *args: {"arm": args[-1]})
    with pytest.raises(ValueError, match="first wave|First wave"):
        study.plan_wave(None, [], set(), {a: [] for a in study.ARMS}, 1)


def test_aligned_diagrams_require_a_confirmed_edit_border(study):
    from build_rsi_lineage_report import aligned_pair

    parent = dict(parent_smiles="Cc1ccccc1", smiles="Cc1ccc(F)cc1")
    drawings = aligned_pair(dict(parent, edit={"atom_index": 4}))
    assert all(x.startswith("data:image/png;base64,iVBOR") for x in drawings)
    assert drawings[0] != drawings[1]
    with pytest.raises(ValueError, match="single attachment"):
        aligned_pair(dict(parent, edit={"atom_index": 0}))


def test_only_training_assays_are_used_after_lock(study, task, tmp_path):
    import build_rsi_lineage_report as report
    from rdkit import Chem

    from ligand_opt.evidence import Evidence
    from ligand_opt.utils import sha256, write_json

    assert report.assay_context(None, None, {}) is None
    task.target.uniprot_id = "P00520"
    task.target.assay_target_id = "T"
    task.target.assays = tmp_path / "assays.csv"
    task.target.assays.write_text(
        "target_id,assay_id,compound_id,endpoint,smiles,value_nm,split\n"
        "T,A,original,IC50,CCOc1ccccc1,12,train\n"
        "T,A,child,IC50,CCOc1ccc(F)cc1,99,test\n"
    )
    task.initial_ligand.reference_sdf = tmp_path / "ref.sdf"
    Chem.MolToMolFile(
        Chem.MolFromSmiles(task.initial_ligand.smiles), str(task.initial_ligand.reference_sdf)
    )
    task.codex.evidence_mode = "required"
    source = tmp_path / "assay_evidence.json"
    write_json(source, Evidence(task).assays)
    write_json(
        tmp_path / "protocol.json",
        dict(
            task=task.model_dump(mode="json"),
            receptor_sha256=sha256(task.target.receptor_pdbqt),
            reference_sha256=sha256(task.initial_ligand.reference_sdf),
            assay_evidence_sha256=sha256(source),
        ),
    )
    members = {"c0000": task.initial_ligand.smiles, "c2001": "CCOc1ccc(F)cc1"}
    context = report.assay_context(tmp_path, task, members)
    assert context["rows"] == 1 and context["split"] == "train"
    assert context["records"]["c0000"]["exact_rows"] == [2]
    assert context["records"]["c2001"]["exact_rows"] == []
    assert context["records"]["c2001"]["nearest_row"] == 2
    source.write_text("{}")
    with pytest.raises(ValueError, match="Unbound"):
        report.assay_context(tmp_path, task, members)


def test_pose_manifest_rejects_rebinding_before_render(study, tmp_path):
    from build_rsi_lineage_report import audit_poses

    from ligand_opt.utils import sha256, write_json

    root = tmp_path / "study"
    source = tmp_path / "poses"
    root.mkdir()
    source.mkdir()
    for k in ("protocol.json", "results.json", "workers.json", "new_children.csv"):
        (root / k).write_text(k)
    for k in ("index.html", "poses.sdf", "poses.csv"):
        (source / k).write_text(k)
    write_json(source / "analysis.json", dict(source={p.name: sha256(p) for p in root.iterdir()}))
    write_json(source / "manifest.json", {p.name: sha256(p) for p in source.iterdir()})
    assert audit_poses(root, source)["source"]["protocol.json"] == sha256(root / "protocol.json")
    (root / "workers.json").write_text("altered")
    with pytest.raises(ValueError, match="Unbound"):
        audit_poses(root, source)
    (source / "poses.sdf").write_text("altered")
    with pytest.raises(ValueError, match="Invalid"):
        audit_poses(root, source)


def test_terminal_order_uses_only_previous_complete_measurements(study):
    from audit_rsi_order import order, route

    prior = [{"primary": 0.9, "second": 0.1}, {"primary": 0.5, "second": 0.5}]
    sequence = order(prior, 0.5)["sequence"]
    assert sequence == ["second", "primary"]
    measured = {"a": {"second": 0.498, "primary": 2.8}, "b": {"primary": 0.5, "second": 0.6}}
    reads = []

    def lookup(key, stage):
        reads.append((key, stage))
        return measured[key][stage]

    last = route(sequence, ["a", "b"], lookup, 0.5, terminal=True)
    assert reads == [("a", "second"), ("b", "second"), ("b", "primary")]
    assert not last["a"]["passed"] and last["b"]["passed"]
    full = route(sequence, ["a", "b"], lookup, 0.5, terminal=False)
    assert full["a"]["observed"] == measured["a"]
    assert [x["passed"] for x in last.values()] == [x["passed"] for x in full.values()]
    assert order([prior[1]], 0.5)["sequence"] == ["primary", "second"]


def test_terminal_order_does_not_treat_failed_docking_as_negative(study):
    from audit_rsi_order import order, route

    for value in [None, np.nan, np.inf]:
        with pytest.raises(ValueError, match="prior pairs"):
            order([dict(primary=1, second=value)], 0.5)
        with pytest.raises(ValueError, match="failure"):
            route(["primary", "second"], ["c1"], lambda c, k: value, 0.5, terminal=True)
    with pytest.raises(ValueError, match="duplicated"):
        route(["primary", "second"], ["c1", "c1"], lambda c, k: 1, 0.5, terminal=True)
