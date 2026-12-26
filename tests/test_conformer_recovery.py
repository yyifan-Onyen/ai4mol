"""The optional 3D recovery must fail closed and leave historical tasks unchanged."""

import json

import pytest
from pydantic import ValidationError
from rdkit import Chem

from ligand_opt import docking
from ligand_opt.models import DockingConfig, Task


def test_recovery_is_explicit_and_old_protocols_are_unchanged(task):
    legacy = task.model_dump(mode="json")
    assert "conformer_fallback" not in legacy["docking"]
    assert json.loads(Task.model_validate(legacy).model_dump_json()) == legacy
    task.docking = DockingConfig(conformer_fallback="heavy_first")
    enabled = task.model_dump(mode="json")
    assert enabled["docking"]["conformer_fallback"] == "heavy_first"
    assert Task.model_validate(enabled) == task
    with pytest.raises(ValidationError):
        DockingConfig(conformer_fallback="ignore_stereo")


@pytest.mark.parametrize("mode", [None, "heavy_first"])
def test_failure_is_bounded_and_does_not_produce_poses(monkeypatch, tmp_path, mode):
    tried = []

    def fail(mol, seed):
        tried.append((mol.GetNumAtoms(), seed))
        return -1

    monkeypatch.setattr(docking, "_embed", fail)
    with pytest.raises(ValueError, match="3D conformer generation failed"):
        docking.prepare_ligand("CCO", 2026, tmp_path, fallback=mode)
    assert tried == ([(9, 2026), (3, 2026)] if mode else [(9, 2026)])
    assert not (tmp_path / "input.sdf").exists()
    assert not (tmp_path / "input.pdbqt").exists()
    marker = tmp_path / "preparation.json"
    if mode:
        assert json.loads(marker.read_text())["status"] == "attempted"
    else:
        assert not marker.exists()


@pytest.mark.parametrize("forced", [True, False])
def test_real_embedding_preserves_stereo_and_uses_same_seed(monkeypatch, tmp_path, forced):
    smiles = "C[C@H](O)F"
    calls = []
    embed = docking._embed

    def attempt(mol, seed):
        calls.append((mol.GetNumAtoms(), seed))
        if forced and len(calls) == 1:
            return -1
        return embed(mol, seed)

    monkeypatch.setattr(docking, "_embed", attempt)
    pdbqt = docking.prepare_ligand(smiles, 2026, tmp_path, fallback="heavy_first")
    assert "ROOT" in pdbqt
    assert calls == ([(9, 2026), (4, 2026)] if forced else [(9, 2026)])
    (mol,) = Chem.SDMolSupplier(str(tmp_path / "input.sdf"))
    assert Chem.MolToSmiles(mol) == smiles
    marker = tmp_path / "preparation.json"
    if forced:
        assert json.loads(marker.read_text()) == {
            "primary": "explicit_h",
            "seed": 2026,
            "fallback": "heavy_first",
            "trigger": "embedding_failed",
            "status": "geometry_verified",
        }
    else:
        assert not marker.exists()


def test_unverified_or_inverted_geometry_cannot_enter_docking():
    smiles = "C[C@H](O)F"
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert docking._embed(mol, 2026) == 0
    docking._verify_recovery(mol, smiles, 0)
    with pytest.raises(ValueError, match="Unconverged"):
        docking._verify_recovery(mol, smiles, 1)
    for wrong in ("C[C@@H](O)F", "C[C@H](O)Cl", "CC(O)F"):
        with pytest.raises(ValueError, match="identity"):
            docking._verify_recovery(mol, wrong, 0)
    mol.GetConformer().Set3D(False)
    with pytest.raises(ValueError, match="invalid"):
        docking._verify_recovery(mol, smiles, 0)
    mol.GetConformer().Set3D(True)
    mol.GetConformer().SetAtomPosition(0, (float("nan"), 1.0, 1.0))
    with pytest.raises(ValueError, match="invalid"):
        docking._verify_recovery(mol, smiles, 0)
