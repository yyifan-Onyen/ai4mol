from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem


@pytest.fixture
def chemistry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_rsi_chemistry

    return audit_rsi_chemistry


def write_sdf(path, tag, duplicate=False):
    mol = Chem.MolFromSmiles("F[C@](Cl)(Br)I")
    assert AllChem.EmbedMolecule(mol, randomSeed=17) == 0
    mol.SetProp("SMILES", tag)
    mol.SetProp("candidate_id", "c0001")
    with Chem.SDWriter(str(path)) as w:
        w.write(mol)
        if duplicate:
            w.write(mol)


def test_structure_reader_validates_stereo_even_if_labels_agree_across_exports(chemistry, tmp_path):
    file = tmp_path / "tagged.sdf"
    source = "F[C@](Cl)(Br)I"
    write_sdf(file, source)
    assert chemistry.sdf_graphs(file) == {"c0001": chemistry.canonical(source)}
    write_sdf(file, "F[C@@](Cl)(Br)I")
    with pytest.raises(ValueError, match="graph identity"):
        chemistry.sdf_graphs(file)


def test_structure_reader_rejects_duplicate_ids(chemistry, tmp_path):
    file = tmp_path / "duplicate.sdf"
    write_sdf(file, "F[C@](Cl)(Br)I", duplicate=True)
    with pytest.raises(ValueError, match="record 2"):
        chemistry.sdf_graphs(file)


def test_edit_replay_checks_real_site_and_parent(chemistry):
    edit = dict(operation="attach", atom_index=0, fragment_smiles="[*]F", rationale="fixture")
    mol = chemistry.apply_edit("CCC", chemistry.Edit.model_validate(edit))
    row = dict(
        arm="parents",
        cid="child",
        parent_id="parent",
        parent_smiles="CCC",
        wave=1,
        smiles=mol,
        edit=edit,
    )

    def check(r):
        return chemistry.verify_step("test", r, {"parent": "CCC"}, {"child": mol})

    assert check(row)["smiles"] == mol
    with pytest.raises(ValueError, match="chemical edit"):
        check(dict(row, edit=dict(edit, atom_index=1)))
    with pytest.raises(ValueError, match="chemical edit"):
        check(dict(row, parent_smiles="CCN"))


def test_edit_replay_requires_parent_observed_on_same_arm_in_prior_wave(chemistry, monkeypatch):
    fake = {"c0000": "CCC", "c0001": "CC(C)F", "c0002": "CC(C)(F)F"}
    monkeypatch.setattr(chemistry, "sdf_graphs", lambda file: fake)
    task = dict(initial_ligand={"smiles": "CCC"}, constraints={"scaffold_smiles": "CC"})
    edit = dict(operation="attach", atom_index=1, fragment_smiles="[*]F", rationale="fixture")
    first = dict(
        arm="fixed", cid="c0001", parent_id="c0000", smiles=fake["c0001"], wave=1, edit=edit
    )
    second = dict(
        arm="rolling", cid="c0002", parent_id="c0001", smiles=fake["c0002"], wave=2, edit=edit
    )
    for inaccessible in [second, dict(second, arm="fixed", wave=1)]:
        with pytest.raises(ValueError, match="unavailable parent"):
            chemistry.inspect_scope("test", task, None, [first, inaccessible], {"c0000": "CCC"})
