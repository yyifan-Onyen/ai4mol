"""Evidence-bound failure attribution and frozen, aggregate procedural memory.

Credits measure observed failure burden, not causal effects or training rewards.
Each distinct failed candidate/action receives one unit, normalized within a run.
No extra model call or docking call is needed to produce this diagnostic.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .utils import sha256, write_json

RULES = {
    'invalid_edit': ('editing', 'Inspect canonical atom indices; use the exact fragment vocabulary '
                     'and permitted valence. Avoid introducing unspecified stereochemistry.'),
    'constraint_failed': ('constraints', 'Preserve the required scaffold; use the reported property '
                          'violations to choose a smaller or less disruptive edit.'),
    'duplicate': ('search', 'Do not repeat this molecule or parent/edit combination; choose a new site '
                  'or operation. Symmetric sites can yield the same canonical molecule.'),
    'docking_failed': ('evaluation', 'Keep the scoring protocol fixed. Inspect the evaluation error; '
                       'do not interpret a backend failure as unfavorable binding.'),
    'non_improving': ('search', 'This edit did not improve its parent under this scoring run. '
                      'Return to the best feasible parent and test a different site or operation. '
                      'Do not infer a universal chemical rule from one docking observation.'),
    'tool_error': ('tool_use', 'Read the tool error and current budget; correct the arguments before '
                   'retrying. Reserve calls for evaluation and submission.'),
    'unsubmitted': ('delivery', 'Submit the best evaluated feasible candidate before ending; text '
                    'alone does not complete the task.'),
    'selection_loss': ('selection', 'Compare all feasible evaluated scores before submission; lower '
                       'is better. Submit the best observed candidate.'),
    'execution_failed': ('runtime', 'Inspect the recorded runtime error; distinguish transport, '
                         'timeout and budget failures from molecular search outcomes.'),
}


def diagnose(records: list[dict], tool_errors: list[dict] = (), summary: dict | None = None) -> dict:
    scored = {r['smiles']: r for r in records if r.get('status') == 'ok'}
    events = []

    def add(kind, evidence, **details):
        stage, repair = RULES[kind]
        events.append({'kind': kind, 'stage': stage, 'evidence': evidence,
                       'repair': repair, **details})

    for record in records:
        if record.get('is_initial'):
            continue
        status = record.get('status')
        kind = {'invalid_edit': 'invalid_edit', 'invalid': 'invalid_edit',
                'constraint_failed': 'constraint_failed', 'duplicate': 'duplicate',
                'failed': 'docking_failed'}.get(status)
        evidence = {'candidate_id': record['candidate_id'], 'status': status,
                    'edit': record.get('edit'), 'parent_smiles': record.get('parent_smiles')}
        if kind:
            evidence.update(error=record.get('error'), violations=record.get('violations'),
                            duplicate_of=record.get('duplicate_of'))
            add(kind, evidence)
        elif status == 'ok':
            parent = scored.get(record.get('parent_smiles'))
            if parent and record['score'] >= parent['score']:
                add('non_improving', {**evidence, 'score': record['score'],
                                     'parent_score': parent['score']},
                    confidence='observed_score_only')
    for error in tool_errors:
        add('tool_error', error)
    if summary:
        if summary['status'] != 'completed':
            add('execution_failed', {'error': summary.get('error'),
                                     'stopping_reason': summary['stopping_reason']})
        if summary['method'] == 'codex' and not summary.get('selected_candidate_id'):
            add('unsubmitted', {'best_observed_candidate_id':
                                summary.get('best_observed_candidate_id')})
        if summary.get('best_score') is not None and summary.get('best_observed_score') is not None:
            # The staged policy deliberately uses a second comparison before submission.
            if summary['method'] not in {'funnel', 'iterative'} and summary['best_score'] > summary['best_observed_score']:
                add('selection_loss', {'selected_score': summary['best_score'],
                                       'best_observed_score': summary['best_observed_score']})
    counts = Counter(e['kind'] for e in events)
    for event in events:
        event['credit'] = 1 / len(events)
    return {'schema_version': 1, 'interpretation': 'Diagnostic failure burden; not causal credit, '
            'not model training. One unit per observed candidate/action or terminal failure.',
            'event_count': len(events), 'counts': dict(counts), 'events': events,
            'repairs': [{'kind': kind, 'count': count, 'credit': count / len(events),
                         'action': RULES[kind][1]} for kind, count in counts.most_common()]}


def compile_memory(run_dirs: list[Path], split_file: Path, output: Path,
                   allow_validation: bool = False) -> dict:
    """Freeze generic procedural lessons, never export SMILES or scores as memory."""
    if output.exists():
        raise ValueError('Memory output must be a new file')
    split = json.loads(split_file.read_text())
    entries = {entry['task_id']: entry for entry in split['entries']}
    if len(entries) != len(split['entries']):
        raise ValueError('Ambiguous split: repeated task IDs')
    counts = Counter()
    sources = []
    seen, imported = set(), set()
    for run in run_dirs:
        run = run.resolve()
        if run in seen:
            continue
        seen.add(run)
        protocol = json.loads((run / 'protocol.json').read_text())
        task_id = protocol['task']['task_id']
        entry = entries.get(task_id, {})
        role = entry.get('split')
        if role != 'experience' and not (allow_validation and role == 'validation'):
            raise ValueError(f'Memory source {task_id} has forbidden split: {role}')
        if entry.get('target') and entry['target'] != protocol['task']['target']['name']:
            raise ValueError('Memory source does not match the declared target')
        if entry.get('receptor_sha256') and entry['receptor_sha256'] != protocol.get('receptor_sha256'):
            raise ValueError('Memory source receptor does not match the split')
        if entry.get('initial_smiles'):
            from .chemistry import canonical

            if canonical(entry['initial_smiles']) != canonical(protocol['task']['initial_ligand']['smiles']):
                raise ValueError('Memory source starting ligand does not match the split')
        summary = json.loads((run / 'summary.json').read_text())
        if summary.get('task_id', task_id) != task_id:
            raise ValueError('Summary and protocol do not describe the same task')
        hashes = {name: sha256(run / name) for name in ('trajectory.jsonl','protocol.json','summary.json')}
        if (run / 'tool_calls.jsonl').is_file():
            hashes['tool_calls.jsonl'] = sha256(run / 'tool_calls.jsonl')
        identity = (hashes['protocol.json'], hashes['trajectory.jsonl'])
        if identity in imported:
            continue
        imported.add(identity)
        latest = {}
        for line in (run / 'trajectory.jsonl').read_text().splitlines():
            record = json.loads(line)
            latest[record['candidate_id']] = record
        errors = []
        if (run / 'tool_calls.jsonl').exists():
            for line in (run / 'tool_calls.jsonl').read_text().splitlines():
                call = json.loads(line)
                if call['result'].get('error') and 'candidate_id' not in call['result']:
                    errors.append(call)
        report = diagnose(list(latest.values()), errors, summary)
        counts.update(report['counts'])
        sources.append({'task_id': task_id, 'split': role, 'run': str(run),
                        'trajectory_sha256': hashes['trajectory.jsonl'],
                        'protocol_sha256': hashes['protocol.json'],
                        'summary_sha256': hashes['summary.json'],
                        'tool_calls_sha256': hashes.get('tool_calls.jsonl')})
    memory = {'schema_version': 1, 'scope': 'generic_procedural_lessons',
              'validation_tuned': any(s['split'] == 'validation' for s in sources),
              'split_sha256': sha256(split_file), 'sources': sources,
              'rules': [{'kind': k, 'observations': n, 'action': RULES[k][1]}
                        for k, n in counts.most_common()]}
    write_json(output, memory)
    return memory


def load_memory(path: Path | None) -> dict:
    if path is None:
        return {'rules': []}
    memory = json.loads(path.read_text())
    if memory.get('schema_version') != 1 or memory.get('scope') != 'generic_procedural_lessons':
        raise ValueError('Unsupported failure memory format')
    # Only allow known procedural guidance; imported free text cannot inject instructions.
    rules = []
    for item in memory['rules']:
        kind = item['kind']
        if kind not in RULES:
            raise ValueError(f'Unknown failure rule: {kind}')
        rules.append({'kind': kind, 'action': RULES[kind][1],
                      'observations': int(item['observations'])})
    return {**memory, 'rules': rules, 'sha256': sha256(path)}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Compile frozen failure-credit memory')
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-validation', action='store_true',
                        help='Explicit development tuning; never use test/reserved trajectories')
    args = parser.parse_args()
    compile_memory(args.runs, args.split, args.output, args.allow_validation)
