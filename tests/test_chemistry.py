import pytest
from rdkit import Chem

from ligand_opt.chemistry import apply_edit, assess, canonical, enumerate_edits, molecule
from ligand_opt.models import Constraints, Edit


def edit(operation, index, fragment=""):
    return Edit(operation=operation, atom_index=index, fragment_smiles=fragment, rationale="test")


def test_attachment_preserves_scaffold_and_stereochemistry():
    parent = "C[C@H](O)c1ccccc1"
    result = apply_edit(parent, edit("attach", 5, "[*]F"))
    assert molecule(result).HasSubstructMatch(molecule(parent), useChirality=True)
    assert "F" in result
    assert "@" in result


def test_scaffold_removal_is_detected_by_constraint_checks():
    parent = "CCOc1ccccc1"
    result = apply_edit(parent, edit("remove_terminal", 0))
    assessment = assess(result, parent, Constraints(scaffold_smiles=parent, min_qed=0))
    assert not assessment["feasible"]
    assert "scaffold_missing" in assessment["violations"]


@pytest.mark.parametrize("smiles", ["", "invalid", "CC.O", "[*]C", "[CH3]"])
def test_invalid_or_unsupported_ligands_are_rejected(smiles):
    with pytest.raises(ValueError):
        molecule(smiles)


def test_atom_index_and_attachment_valence_are_checked():
    with pytest.raises(ValueError):
        apply_edit("CC", edit("attach", 20, "[*]F"))
    with pytest.raises(ValueError):
        apply_edit("CC(C)(C)C", edit("attach", 1, "[*]F"))
    with pytest.raises(ValueError):
        apply_edit("CC", edit("attach", 0, "[*]C[*]"))


def test_new_unspecified_stereocenters_are_rejected():
    with pytest.raises(ValueError, match="stereochemistry"):
        apply_edit("CCO", edit("attach", 1, "[*]F"))


def test_rule_proposals_are_seeded_and_chemical_identity_is_canonical():
    assert enumerate_edits("CCO", 13) == enumerate_edits("CCO", 13)
    assert enumerate_edits("CCO", 13) != enumerate_edits("CCO", 14)
    assert canonical("OCC") == canonical("CCO")
    assert canonical("C[C@H](O)F") != canonical("C[C@@H](O)F")


def test_properties_and_hard_constraints_remain_separate():
    constraints = Constraints(scaffold_smiles="c1ccccc1", max_mw=80, min_qed=0)
    result = assess("Oc1ccccc1", "Oc1ccccc1", constraints)
    assert result["similarity"] == 1
    assert not result["feasible"]
    assert "molecular_weight_above_maximum" in result["violations"]
    assert Chem.MolFromSmiles("Oc1ccccc1") is not None
