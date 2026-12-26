"""Scaffold diagnostics are geometry measurements in the original receptor frame."""

import base64
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem


@pytest.fixture
def poses(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_rsi_poses

    return audit_rsi_poses


def molecule(smiles="CC", shift=(0, 0, 0)):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (1.5 * i + shift[0], shift[1], shift[2]))
    mol.AddConformer(conf)
    return mol


def test_scaffold_equivalence_preserves_rigid_displacement(poses):
    query = Chem.MolFromSmarts("CC")
    xyz, maps = poses.maps(molecule(), query)
    assert set(maps) == {(0, 1), (1, 0)}
    assert poses.deviation(xyz, xyz[:1, ::-1, :]) == 0.0
    displaced, _ = poses.maps(molecule(shift=(3, 0, -4)), query)
    assert poses.deviation(displaced, xyz) == pytest.approx(5)
    with pytest.raises(ValueError, match="shapes"):
        poses.deviation(xyz, xyz[:, :1])
    with pytest.raises(ValueError, match="shapes"):
        poses.deviation(xyz[:0], xyz)


def test_pose_must_be_unambiguous_and_3d(poses, tmp_path):
    query = Chem.MolFromSmarts("CC")
    mol = molecule("CCC")
    path = tmp_path / "candidate.sdf"
    Chem.MolToMolFile(mol, str(path))
    with pytest.raises(ValueError, match="distinct core"):
        poses.load_pose(path, "CCC", query)
    with pytest.raises(ValueError, match="identity"):
        poses.load_pose(path, "CC", query)
    with pytest.raises(ValueError, match="mapping"):
        poses.maps(mol, Chem.MolFromSmarts("NN"))
    mol.GetConformer().Set3D(False)
    with pytest.raises(ValueError, match="3-D"):
        poses.maps(mol, query)
    mol.GetConformer().Set3D(True)
    mol.AddConformer(mol.GetConformer(), assignId=True)
    with pytest.raises(ValueError, match="3-D"):
        poses.maps(mol, query)
    mol = molecule()
    mol.GetConformer().SetAtomPosition(0, (np.nan, 1, 0))
    with pytest.raises(ValueError, match="mapping"):
        poses.maps(mol, query)


def test_geometry_bins_are_descriptive_and_exclude_parent(poses):
    row = dict(gain_2026=0.5, gain_2030=0.5, rmsd_2026_A=2, rmsd_2030_A=2, pair_rmsd_A=3)
    rows = [dict(row, cid="c0000"), dict(row, cid="c1000", gain_2030=0.498)]
    with pytest.raises(ValueError, match="Empty"):
        poses.counts(rows[:1])
    result = poses.counts([*rows, dict(row, cid="c1001", rmsd_2026_A=12)])
    assert result["all"]["n"] == result["all"]["primary_pass"] == 2
    assert result["all"]["both_pass"] == 1
    assert result["within_ref_both"]["n"] == 1
    assert not result["within_ref_both"]["both_pass"]
    assert result["within_each_other"]["median_gain_2030"] is None


def test_embedded_downloads_are_exact_and_limited_to_local_files(poses, tmp_path):
    html = '<body><a href="data.csv">data</a></body>'
    contents = b"\x00</script>\xe6\x96\x87\r\n"
    path = tmp_path / "data.csv"
    path.write_bytes(contents)
    result = poses.attach(html, tmp_path, ("data.csv",))
    assert base64.b64encode(contents).decode() in result
    assert result.count("</script>") == 1
    for names in [("data.csv", "data.csv"), ("../data.csv",), ("data.py",), ("other.csv",)]:
        with pytest.raises(ValueError):
            poses.attach(html, tmp_path, names)
    with pytest.raises(ValueError):
        poses.attach(html * 2, tmp_path, ("data.csv",))
    (tmp_path / "link.csv").symlink_to(path)
    with pytest.raises(ValueError, match="attachment"):
        poses.attach(html.replace("data.csv", "link.csv"), tmp_path, ("link.csv",))
