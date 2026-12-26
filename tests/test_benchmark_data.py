import csv
import hashlib
import io
import json
import lzma
import shutil
import tarfile
import zipfile

import pytest

from ligand_opt.benchmark_data import available_benchmark_targets, prepare_benchmark
from ligand_opt.benchmark_download import (
    SOURCES,
    download,
    extract_tar,
    extract_xz,
    extract_zip,
    fetch_benchmark,
    verify,
)
from ligand_opt.chemistry import assess
from ligand_opt.models import Constraints, load_task


def test_official_smarts_keeps_ring_and_bond_constraints():
    constraints = Constraints(scaffold_smarts='[#6&R]1:&@[#6&R]:&@[#6&R]:&@[#6&R]:&@[#6&R]:&@[#6&R]:&@1',
                              min_qed=0, min_similarity=0)
    assert assess('Cc1ccccc1', 'c1ccccc1', constraints)['feasible']
    assert 'scaffold_missing' in assess('C1CCCCC1', 'c1ccccc1', constraints)['violations']
    with pytest.raises(ValueError, match='exactly one'):
        Constraints(scaffold_smiles='C', scaffold_smarts='[#6]')
    with pytest.raises(ValueError, match='Invalid or empty'):
        assess('CC', 'CC', Constraints(scaffold_smarts='bad['))


def test_checksum_rejects_corrupted_existing_download(tmp_path):
    path = tmp_path / 'data'
    path.write_bytes(b'bad')
    spec = {'name': 'data', 'size': 3, 'md5': hashlib.md5(b'yes').hexdigest()}
    with pytest.raises(ValueError, match='Checksum'):
        verify(path, spec)
    with pytest.raises(ValueError, match='Checksum'):
        download(spec, tmp_path)


def test_extract_rejects_path_traversal_and_excludes_generated_answers(tmp_path):
    path = tmp_path / 'archive.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('root/T/T_prep.pdb', 'protein')
        archive.writestr('root/T/reference_active_molecules/Hit2Lead/core.csv', 'reference')
        archive.writestr('root/T/Round1/generated/results.sdf', 'answers')
    report = extract_zip(path, tmp_path / 'out', inputs_only=True)
    assert report['files'] == 2
    assert not (tmp_path / 'out/root/T/Round1').exists()
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('../escape', 'bad')
    with pytest.raises(ValueError, match='Unsafe'):
        extract_zip(path, tmp_path / 'out')
    assert not (tmp_path / 'escape').exists()


def test_dockstring_adaptation_preserves_split_box_and_excludes_labels(tmp_path):
    base = tmp_path / 'datasets/dockstring'
    resources = base / 'source' / f'dockstring-{SOURCES["dockstring"][1]}' / 'dockstring/resources/targets'
    resources.mkdir(parents=True)
    (resources / 'ABL1_target.pdbqt').write_text('receptor')
    (resources / 'ABL1_conf.txt').write_text(
        'center_x = 1\ncenter_y = 2\ncenter_z = 3\nsize_x = 20\nsize_y = 22\nsize_z = 24\n')
    raw = base / 'raw'
    raw.mkdir()
    with (raw / 'dockstring-dataset.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerows([['inchikey', 'smiles', 'ABL1'], ['test-A', 'Cc1ccccc1', '-99'],
                          ['train-A', 'Oc1ccccc1', '-1'], ['train-B', 'Nc1ccccc1', '-90']])
    with (raw / 'cluster_split.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerows([['inchikey', 'cluster', 'split'], ['test-A', '1', 'test'],
                          ['train-A', '2', 'train'], ['train-B', '3', 'train']])
    report = prepare_benchmark('dockstring', ['ABL1'], 1, tmp_path)
    assert report['task_count'] == 1
    assert report['tasks'][0]['source_inchikey'] == 'train-A'
    from pathlib import Path
    path = Path(report['tasks'][0]['path'])
    task = load_task(path)
    assert task.target.pocket.center == (1, 2, 3)
    assert task.target.pocket.size == (20, 22, 24)
    assert task.budget.max_docking_evaluations == 2
    assert '-99' not in path.read_text() and '-90' not in path.read_text()
    with pytest.raises(ValueError, match='empty'):
        prepare_benchmark('dockstring', ['ABL1'], 1, tmp_path)


def test_range_download_checks_response_and_publishes_only_verified_file(tmp_path, monkeypatch):
    import ligand_opt.benchmark_download as module
    payload = b'benchmark-data'
    spec = {'name': 'data', 'url': 'https://example.invalid/data', 'size': len(payload),
            'md5': hashlib.md5(payload).hexdigest()}

    class Response:
        status_code = 206
        headers = {'Content-Range': f'bytes 0-{len(payload)-1}/{len(payload)}'}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield payload

    monkeypatch.setattr(module.requests, 'get', lambda *a, **kw: Response())
    result = download(spec, tmp_path)
    assert result['md5'] == spec['md5']
    assert (tmp_path / 'data').read_bytes() == payload
    assert not (tmp_path / 'data.chunks').exists()
    (tmp_path / 'data').unlink()
    Response.status_code = 200
    monkeypatch.setattr(module.time, 'sleep', lambda _: None)
    with pytest.raises(ValueError, match='honor range'):
        download(spec, tmp_path)
    assert not (tmp_path / 'data').exists()


@pytest.mark.parametrize('workers', [1, 3])
def test_molgen_adapter_keeps_official_core_and_audits_invalid_series(tmp_path, monkeypatch, workers):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    import ligand_opt.benchmark_data as module
    from ligand_opt.utils import sha256, write_json
    target = tmp_path / 'inputs/P12345'
    series = target / 'reference_active_molecules/Hit2Lead'
    series.mkdir(parents=True)
    (target / 'P12345_prep.pdb').write_text('fixture protein')
    receptor = tmp_path / 'receptor.pdbqt'
    receptor.write_text('fixture receptor')
    monkeypatch.setattr(module, 'prepare_receptor', lambda *a: receptor)
    mol = Chem.AddHs(Chem.MolFromSmiles('Oc1ccccc1'))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    for identity in ['Sries001', 'Sries002']:
        with Chem.SDWriter(str(series / f'P12345_{identity}_reference_ligand_pose_with_h.sdf')) as writer:
            writer.write(mol)
    with (series / 'top5_common_scaffold_info.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerows([['SeriseID', 'Scaffold', 'UniProt_ID'],
                          ['Sries001', '[#15]', 'P12345'],
                          ['Sries002', 'c1ccccc1', 'P12345']])
    other = target.parent / 'P23456'
    shutil.copytree(target, other)
    for path in other.rglob('*'):
        if path.is_file() and 'P12345' in path.name:
            path.rename(path.with_name(path.name.replace('P12345', 'P23456')))
    table = other / 'reference_active_molecules/Hit2Lead/top5_common_scaffold_info.csv'
    table.write_text(table.read_text().replace('P12345', 'P23456'))
    reference = tmp_path / 'refs/first.json'
    write_json(reference, {
        'schema_version': 1, 'retrieved_at': '2026-12-12',
        'target': {'pdb_id': None, 'uniprot_id': 'P12345', 'receptor_sha256': sha256(receptor)},
        'sources': {'uniprot': {'status': 'ok', 'data': {'accession': 'P12345'}}},
    })
    report = prepare_benchmark('molgenbench', ['P12345', 'P23456'], 1, tmp_path,
                               input_root=tmp_path / 'inputs', workers=workers,
                               references_dir=reference.parent)
    assert report['task_count'] == 2
    assert [t['target'] for t in report['tasks']] == ['P12345', 'P23456']
    assert [t['target'] for t in report['rejected']] == ['P12345', 'P23456']
    assert report['unfulfilled_targets'] == []
    assert report['tasks'][0]['source_series'] == 'Sries002'
    assert report['rejected'][0]['source_id'] == 'Sries001'
    from pathlib import Path
    task = load_task(Path(report['tasks'][0]['path']))
    assert report['tasks_with_references'] == 1
    assert task.target.references == reference
    assert report['tasks'][0]['task_sha256'] == sha256(Path(report['tasks'][0]['path']))
    assert load_task(Path(report['tasks'][1]['path'])).target.references is None
    assert task.constraints.scaffold_smarts == 'c1ccccc1'
    assert task.constraints.scaffold_smiles is None
    assert task.target.uniprot_id == 'P12345'
    assert min(task.target.pocket.size) >= 20
    assert task.initial_ligand.reference_sdf.is_file()


def test_full_archive_extraction_repairs_existing_files_and_keeps_outputs(tmp_path):
    archive = tmp_path / 'data.zip'
    with zipfile.ZipFile(archive, 'w') as zipped:
        zipped.writestr('T/T_prep.pdb', 'protein')
        zipped.writestr('T/Round1/generated.sdf', 'outputs')
    out = tmp_path / 'out'
    extract_zip(archive, out, inputs_only=True)
    # Same size corruption must not pass a size-only resume check.
    (out / 'T/T_prep.pdb').write_text('CORRUPT')
    report = extract_zip(archive, out)
    assert report['files'] == 2
    assert (out / 'T/T_prep.pdb').read_text() == 'protein'
    assert (out / 'T/Round1/generated.sdf').read_text() == 'outputs'
    archive = tmp_path / 'ABL1.sdf.xz'
    archive.write_bytes(lzma.compress(b'ligand pose'))
    report = extract_xz(archive, out)
    assert (out / 'ABL1.sdf').read_bytes() == b'ligand pose'
    assert report['sha256'] == hashlib.sha256(b'ligand pose').hexdigest()


@pytest.mark.parametrize('kind', ['parent', 'absolute', 'symlink', 'hardlink'])
def test_tar_rejects_unsafe_members(tmp_path, kind):
    archive = tmp_path / 'data.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        member = tarfile.TarInfo({'parent': '../escape', 'absolute': '/escape'}.get(kind, 'link'))
        if kind in ('symlink', 'hardlink'):
            member.type = tarfile.SYMTYPE if kind == 'symlink' else tarfile.LNKTYPE
            member.linkname = '../escape'
        tar.addfile(member, io.BytesIO(b''))
    with pytest.raises(ValueError, match='Unsafe'):
        extract_tar(archive, tmp_path / 'out')


def test_full_molgen_download_extracts_both_archives_and_preserves_manifest(tmp_path, monkeypatch):
    import ligand_opt.benchmark_download as module
    raw = tmp_path / 'datasets/molgenbench/raw'
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / 'source.zip', 'w') as zipped:
        zipped.writestr('source/README', 'source')
    with zipfile.ZipFile(raw / 'MolGenBench_Version4.zip', 'w') as zipped:
        zipped.writestr('MolGenBench_Version4/T/T_prep.pdb', 'protein')
        zipped.writestr('MolGenBench_Version4/T/Round1/generated.sdf', 'outputs')
    with tarfile.open(raw / 'sampling_raw_version1.tar.gz', 'w:gz') as tar:
        member = tarfile.TarInfo('sampling/result.sdf')
        member.size = 6
        tar.addfile(member, io.BytesIO(b'sample'))
    specs = []
    for name in ['MolGenBench_Version4.zip', 'sampling_raw_version1.tar.gz']:
        payload = (raw / name).read_bytes()
        specs.append({'name': name, 'size': len(payload),
                      'md5': hashlib.md5(payload).hexdigest()})
    monkeypatch.setitem(module.RELEASE_FILES, 'molgenbench', specs)
    monkeypatch.setattr(module, 'MOLGEN_FILE', specs[0])
    report = fetch_benchmark('molgenbench', tmp_path, scope='full')
    assert len(report['files']) == 2
    assert report['extraction']['files'] == 2
    assert report['extraction']['sampling_raw_version1']['files'] == 1
    base = raw.parent
    assert (base / 'extracted/sampling_raw_version1/sampling/result.sdf').read_bytes() == b'sample'
    fetch_benchmark('molgenbench', tmp_path, scope='inputs')
    assert json.loads((base / 'download_manifest.json').read_text())['download_scope'] == 'full'


def test_all_target_discovery_ignores_historical_sampling_tree(tmp_path):
    base = tmp_path / 'datasets'
    raw = base / 'dockstring/raw'
    raw.mkdir(parents=True)
    (raw / 'dockstring-dataset.tsv').write_text('inchikey\tsmiles\tDRD2\tABL1\n')
    assert available_benchmark_targets('dockstring', tmp_path) == ['ABL1', 'DRD2']
    inputs = base / 'molgenbench/extracted'
    for relative in ['MolGenBench_Version4/P24941/P24941_prep.pdb',
                     'sampling_raw_version1/P00000_prep.pdb']:
        path = inputs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture')
    assert available_benchmark_targets('molgenbench', tmp_path) == ['P24941']
