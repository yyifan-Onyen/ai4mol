"""Convert public benchmark inputs to audited ligopt task manifests.

These are local-edit adaptations, not implementations of the upstream leaderboards.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .benchmark_download import DATA_ROOT, SOURCES
from .chemistry import assess, canonical
from .models import Constraints, Ligand, Pocket, Target, Task, load_task
from .target_references import bind_reference, reference_index
from .utils import sha256, versions, write_json


def molgen_input_root(base: Path, input_root: Path | None = None) -> Path:
    if input_root is not None:
        return input_root.resolve()
    version4 = base / 'extracted/MolGenBench_Version4'
    return version4 if version4.is_dir() else base / 'extracted'


def available_benchmark_targets(name: str, data_root: Path = DATA_ROOT,
                                input_root: Path | None = None) -> list[str]:
    base = data_root.resolve() / 'datasets' / name
    if name == 'dockstring':
        with (base / 'raw/dockstring-dataset.tsv').open() as stream:
            return sorted(k for k in next(csv.reader(stream, delimiter='\t'))
                          if k not in ('inchikey', 'smiles'))
    if name == 'molgenbench':
        root = molgen_input_root(base, input_root)
        return sorted({p.name.removesuffix('_prep.pdb') for p in root.rglob('*_prep.pdb')})
    raise ValueError('Unknown benchmark')


def task_profile(task: Task, profile: str) -> Task:
    if profile == 'smoke':
        task.budget.max_steps = 2
        task.budget.max_docking_evaluations = 2
        task.budget.candidates_per_step = 1
        task.budget.max_proposals = 12
        task.codex.max_tool_calls = 20
        task.docking.exhaustiveness = 2
    elif profile == 'agent':
        task.budget.max_steps = 6
        task.budget.max_docking_evaluations = 5
        task.budget.candidates_per_step = 2
        task.budget.max_proposals = 12
        task.codex.max_tool_calls = 48
        task.codex.reasoning_effort = 'medium'
        task.codex.timeout_seconds = 900
    elif profile != 'standard':
        raise ValueError('Unknown profile')
    return task


def save_task(task: Task, path: Path, profile: str) -> dict:
    task = task_profile(task, profile)
    assessment = assess(task.initial_ligand.smiles, task.initial_ligand.smiles, task.constraints)
    if not assessment['feasible']:
        raise ValueError('Initial ligand violates constraints: ' + ','.join(assessment['violations']))
    if path.exists():
        raise ValueError(f'Refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(task.model_dump(mode='json'), sort_keys=False))
    load_task(path)
    return {'task_id': task.task_id, 'target': task.target.name, 'path': str(path),
            'task_sha256': sha256(path), 'receptor_sha256': sha256(task.target.receptor_pdbqt),
            'initial_smiles': task.initial_ligand.smiles, 'evaluation_role': 'development_only'}


def dockstring_tasks(base: Path, output: Path, targets: list[str], per_target: int,
                     profile: str, source_split: str) -> tuple[list, list]:
    _, commit = SOURCES['dockstring']
    resources = base / 'source' / f'dockstring-{commit}' / 'dockstring/resources/targets'
    with (base / 'raw/cluster_split.tsv').open() as stream:
        membership = {r['inchikey']: (r['split'], r['cluster'])
                      for r in csv.DictReader(stream, delimiter='\t')}
    configurations = {}
    for target in targets:
        config = resources / f'{target}_conf.txt'
        if not config.is_file():
            raise ValueError(f'Unknown DOCKSTRING target: {target}')
        pairs = [line.split('=') for line in config.read_text().splitlines() if '=' in line]
        config_values = {k.strip(): float(v.strip()) for k, v in pairs}
        configurations[target] = Pocket(
            center=tuple(config_values[f'center_{axis}'] for axis in 'xyz'),
            size=tuple(config_values[f'size_{axis}'] for axis in 'xyz'))
    counts = dict.fromkeys(targets, 0)
    tasks, rejected = [], []
    # Preserve source order, never sort/select by the published docking score.
    with (base / 'raw/dockstring-dataset.tsv').open() as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        for row in reader:
            key = row['inchikey']
            split, cluster = membership.get(key, ('missing', 'missing'))
            if split != source_split:
                continue
            for target in targets:
                if counts[target] >= per_target:
                    continue
                try:
                    if not math.isfinite(float(row[target])):
                        raise ValueError('Missing source docking result')
                    smiles = canonical(row['smiles'])
                    scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
                    if not scaffold:
                        raise ValueError('No ring scaffold')
                    task = Task(
                        task_id=f'dockstring_{target}_{key}',
                        target=Target(name=target, pocket=configurations[target],
                                      receptor_pdbqt=resources / f'{target}_target.pdbqt'),
                        initial_ligand=Ligand(smiles=smiles),
                        constraints=Constraints(scaffold_smiles=scaffold),
                        provenance='DOCKSTRING adapted local editing; published scores excluded '
                                   'from observations; all ligands rescored with current Vina.',
                    )
                    entry = save_task(task, output / f'{task.task_id}.yaml', profile)
                    entry.update(source_inchikey=key, source_split=split, source_cluster=cluster)
                    tasks.append(entry)
                    counts[target] += 1
                except (ValueError, KeyError) as exc:
                    rejected.append({'target': target, 'source_id': key, 'reason': str(exc)})
            if all(count == per_target for count in counts.values()):
                break
    return tasks, rejected


def prepare_receptor(pdb: Path, prefix: Path) -> Path:
    executable = Path(sys.executable).parent / 'mk_prepare_receptor.py'
    if not executable.is_file():
        found = shutil.which('mk_prepare_receptor.py')
        if not found:
            raise ValueError('Meeko receptor preparation command missing')
        executable = Path(found)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pdbqt, record = prefix.with_suffix('.pdbqt'), prefix.with_suffix('.json')
    expected = {'source_pdb_sha256': sha256(pdb), 'meeko': versions()['meeko']}
    if pdbqt.is_file() and record.is_file():
        previous = json.loads(record.read_text())
        if all(previous.get(k) == v for k, v in expected.items()) and previous.get('pdbqt_sha256') == sha256(pdbqt):
            return pdbqt
        raise ValueError('Existing receptor provenance differs')
    log = prefix.with_suffix('.log')
    command = [str(executable), '--read_pdb', str(pdb), '-o', str(prefix), '-p']
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=stream, timeout=180, check=False)
    if result.returncode or not pdbqt.is_file():
        raise ValueError(f'Receptor preparation failed; no residues silently removed. See {log}')
    write_json(record, {**expected, 'pdbqt_sha256': sha256(pdbqt), 'command': command})
    return pdbqt


def molgenbench_tasks(base: Path, output: Path, targets: list[str], per_target: int,
                      profile: str, input_root: Path | None, workers: int = 1) -> tuple[list, list]:
    root = molgen_input_root(base, input_root)
    pdb_index: dict[str, list[Path]] = {}
    for pdb in root.rglob('*_prep.pdb'):
        pdb_index.setdefault(pdb.name.removesuffix('_prep.pdb'), []).append(pdb)
    def prepare_target(target):
        tasks, rejected = [], []
        matches = sorted(pdb_index.get(target, []))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one prepared PDB for {target}, found {len(matches)}')
        pdb = matches[0]
        series_dir = pdb.parent / 'reference_active_molecules/Hit2Lead'
        info = series_dir / 'top5_common_scaffold_info.csv'
        try:
            receptor = prepare_receptor(pdb, output / 'receptors' / target)
        except (ValueError, subprocess.TimeoutExpired) as exc:
            rejected.append({'target': target, 'source_id': None, 'reason': str(exc)})
            return tasks, rejected
        with info.open() as stream:
            series = sorted(csv.DictReader(stream), key=lambda r: r['SeriseID'])
        count = 0
        for row in series:
            if count >= per_target:
                break
            identity = row['SeriseID']
            reference = series_dir / f'{target}_{identity}_reference_ligand_pose_with_h.sdf'
            try:
                if row['UniProt_ID'] != target:
                    raise ValueError('Series target identity mismatch')
                mol = next(iter(Chem.SDMolSupplier(str(reference), removeHs=True)), None)
                if mol is None or not mol.GetNumConformers():
                    raise ValueError('Invalid reference ligand pose')
                smiles = canonical(Chem.MolToSmiles(mol))
                coords = np.asarray(mol.GetConformer().GetPositions())
                if not np.isfinite(coords).all():
                    raise ValueError('Nonfinite reference coordinates')
                # Project adaptation: a reference-centered search box with 6 Å per-side margin.
                pocket = Pocket(center=tuple((coords.max(0) + coords.min(0)) / 2),
                                size=tuple(np.maximum(20, coords.max(0) - coords.min(0) + 12)))
                task = Task(
                    task_id=f'molgenbench_{target}_{identity}',
                    target=Target(name=target, uniprot_id=target, receptor_pdbqt=receptor,
                                  pocket=pocket),
                    initial_ligand=Ligand(smiles=smiles, reference_sdf=reference),
                    constraints=Constraints(scaffold_smarts=row['Scaffold']),
                    provenance='MolGenBench H2L adapted full-ligand local editing, using official '
                               'series SMARTS core and reference pose. Project Vina and box; '
                               'not the official fragment-completion/200-sample protocol.',
                )
                entry = save_task(task, output / f'{task.task_id}.yaml', profile)
                entry.update(source_series=identity, source_reference=str(reference),
                             source_reference_sha256=sha256(reference),
                             scaffold_table_sha256=sha256(info), source_pdb_sha256=sha256(pdb))
                tasks.append(entry)
                count += 1
            except (ValueError, OSError) as exc:
                rejected.append({'target': target, 'source_id': identity, 'reason': str(exc)})
        return tasks, rejected

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(prepare_target, targets))
    tasks = [task for batch, _ in results for task in batch]
    rejected = [entry for _, batch in results for entry in batch]
    return tasks, rejected


def prepare_benchmark(name: str, targets: list[str], per_target: int = 2,
                      data_root: Path = DATA_ROOT, profile: str = 'smoke',
                      source_split: str = 'train', output: Path | None = None,
                      input_root: Path | None = None, workers: int = 1,
                      references_dir: Path | None = None) -> dict:
    if not 1 <= workers <= 16:
        raise ValueError("Workers must be between 1 and 16")
    if not 1 <= per_target <= 1000 or not targets or len(set(targets)) != len(targets):
        raise ValueError('Supply unique targets and per-target count between 1 and 1000')
    if any(not t.replace('_', '').isalnum() for t in targets):
        raise ValueError('Invalid target identifier')
    base = data_root.resolve() / 'datasets' / name
    index = reference_index(references_dir) if references_dir else {}
    output = (output or base / 'prepared' / profile).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output must be empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    if name == 'dockstring':
        tasks, rejected = dockstring_tasks(base, output, targets, per_target, profile, source_split)
    elif name == 'molgenbench':
        tasks, rejected = molgenbench_tasks(base, output, targets, per_target, profile, input_root, workers)
    else:
        raise ValueError('Unknown benchmark')
    # Resolve after selection so missing evidence never changes the benchmark sample.
    for entry in tasks:
        entry['references'] = None
        if index:
            path = Path(entry['path'])
            task = load_task(path)
            bind_reference(task, index)
            if task.target.references:
                path.write_text(yaml.safe_dump(task.model_dump(mode='json'), sort_keys=False))
                entry.update(task_sha256=sha256(path), references=str(task.target.references))
    counts = {target: sum(t['target'] == target for t in tasks) for target in targets}
    report = {'benchmark': name, 'protocol': 'ligopt-adaptation-v1', 'profile': profile,
              'requested_targets': targets, 'requested_per_target': per_target,
              'task_count': len(tasks), 'tasks': tasks, 'rejected': rejected,
              'tasks_with_references': sum(bool(t['references']) for t in tasks),
              'tasks_per_target': counts,
              'unfulfilled_targets': [t for t, count in counts.items() if count < per_target],
              'input_root': str(input_root) if input_root else None,
              'selection': 'Source-order feasible ligands / sorted series; no score ranking.',
              'scope': 'Development-only integration tasks. Not held-out RSI evaluation. '
                       'Reserve disjoint target/scaffold groups before learning any memory.',
              'official_leaderboard_comparable': False, 'versions': versions()}
    write_json(output / 'manifest.json', report)
    return report
