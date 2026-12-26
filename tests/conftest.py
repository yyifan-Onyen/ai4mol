from pathlib import Path

import pytest

from ligand_opt.models import Budget, Constraints, Ligand, Pocket, Target, Task


@pytest.fixture
def task(tmp_path: Path):
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text("fixture receptor for mocked harness tests\n")
    return Task(
        task_id="test",
        target=Target(
            name="test-target",
            receptor_pdbqt=receptor,
            pocket=Pocket(center=(0, 0, 0), size=(10, 10, 10)),
        ),
        initial_ligand=Ligand(smiles="CCOc1ccccc1"),
        constraints=Constraints(
            scaffold_smiles="c1ccccc1", min_similarity=0, min_qed=0, max_mw=1000
        ),
        budget=Budget(
            max_steps=3, max_docking_evaluations=2, candidates_per_step=1, max_proposals=10
        ),
    )
