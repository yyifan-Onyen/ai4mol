"""Freeze a small development split and run matched Codex harness comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from ligand_opt.benchmark_download import DATA_ROOT as ROOT
from ligand_opt.models import load_task
from ligand_opt.runner import benchmark
from ligand_opt.utils import sha256, write_json

SOURCES = {'dockstring': 'full_release_smoke', 'molgenbench': 'full_release_parallel_smoke'}


def freeze(output):
    if output.exists():
        raise ValueError('Refusing to replace a frozen split')
    output.mkdir(parents=True)
    entries = []
    for dataset, folder in SOURCES.items():
        source = ROOT / 'datasets' / dataset / 'prepared' / folder
        manifest = json.loads((source / 'manifest.json').read_text())
        targets = sorted({r['target'] for r in manifest['tasks']},
                         key=lambda t: hashlib.sha256(f'2026:{dataset}:{t}'.encode()).hexdigest())
        validation = set(targets[:max(2, len(targets) // 5)])
        reserved = set(targets[max(2, len(targets) // 5):max(4, 2 * (len(targets) // 5))])
        pilot = set(targets[:2])
        for row in manifest['tasks']:
            split = 'validation' if row['target'] in validation else (
                'reserved' if row['target'] in reserved else 'experience')
            entry = {**row, 'dataset': dataset, 'split': split,
                     'pilot': row['target'] in pilot}
            if entry['pilot']:
                task = load_task(Path(row['path']))
                task.budget.max_steps = 4
                task.budget.max_docking_evaluations = 4
                task.budget.candidates_per_step = 2
                task.budget.max_proposals = 8
                task.codex.timeout_seconds = 600
                path = output / f'{task.task_id}.yaml'
                path.write_text(yaml.safe_dump(task.model_dump(mode='json'), sort_keys=False))
                entry.update(pilot_path=str(path), pilot_sha256=sha256(path))
            entries.append(entry)
    write_json(output / 'split.json', {
        'protocol': 'ligopt-validation-pilot-v1', 'seed': 2026,
        'scope': 'Project development split within each adapted dataset; not official validation. '
                 'Target-disjoint within dataset only; shared scaffolds and cross-dataset target '
                 'overlap are possible. Reserved tasks are not an independently clean test set '
                 'because all source tasks were previously development_only.',
        'entries': entries,
    })


def run(split_dir, output, memory=None, failure_credit=True):
    manifest = json.loads((split_dir / 'split.json').read_text())
    tasks = []
    for entry in manifest['entries']:
        if entry['pilot']:
            path = Path(entry['pilot_path'])
            if sha256(path) != entry['pilot_sha256']:
                raise ValueError('Frozen task changed')
            task = load_task(path)
            task.codex.failure_credit = failure_credit
            task.codex.failure_memory = memory.resolve() if memory else None
            tasks.append(task)
    return benchmark(tasks, ['codex'], [2026], output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'run'])
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--memory', type=Path)
    parser.add_argument('--no-failure-credit', action='store_true')
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.split)
    else:
        if args.output is None:
            parser.error('--output is required for run')
        print(json.dumps(run(args.split, args.output, args.memory,
                             not args.no_failure_credit)['aggregates'], indent=2))
