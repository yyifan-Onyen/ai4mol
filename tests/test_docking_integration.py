import os
from pathlib import Path

import pytest
from rdkit import Chem

from ligand_opt.docking import dock
from ligand_opt.models import load_task


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("RUN_DOCKING_TESTS") != "1", reason="Set RUN_DOCKING_TESTS=1")
def test_real_vina_roundtrip_preserves_ligand_identity(tmp_path):
    manifest = Path(__file__).resolve().parents[1] / "data/demo/task.yaml"
    if not manifest.exists():
        pytest.skip("Run ligopt fetch-demo first")
    task = load_task(manifest)
    task.initial_ligand.smiles = "Oc1ccccc1"
    task.initial_ligand.reference_sdf = None
    task.docking.exhaustiveness = 1
    task.docking.n_poses = 1
    result = dock("Oc1ccccc1", task, tmp_path / "dock", 13)
    assert result["status"] == "ok", result
    mol = next(iter(Chem.SDMolSupplier(result["pose_sdf"], removeHs=True)))
    assert Chem.MolToSmiles(mol) == "Oc1ccccc1"
    assert isinstance(result["score"], float)
    assert result["contacts"]["distance_contacts"]
