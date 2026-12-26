"""Compare matched validation runs, retaining failures and all resource counts."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from ligand_opt.failure_credit import diagnose
from ligand_opt.utils import write_json


def compare(baseline, candidate):
    def read(root):
        report = json.loads((root / 'benchmark.json').read_text())
        for run in report['runs']:
            directory = Path(run['output_directory'])
            records = {}
            for line in (directory / 'trajectory.jsonl').read_text().splitlines():
                record = json.loads(line)
                records[record['candidate_id']] = record
            calls = [json.loads(line) for line in (directory / 'tool_calls.jsonl')
                     .read_text().splitlines()] if (directory / 'tool_calls.jsonl').exists() else []
            errors = [c for c in calls if c['result'].get('error')
                      and 'candidate_id' not in c['result']]
            run['failure_credit'] = diagnose(list(records.values()), errors, run)
            # Recover cache accounting from the recorded SDK events, including old runs.
            if (directory / 'codex_events.jsonl').exists():
                for line in (directory / 'codex_events.jsonl').read_text().splitlines():
                    event = json.loads(line)
                    if event['method'] == 'thread/tokenUsage/updated':
                        usage = event['params']['tokenUsage']['total']
                        run['api_usage']['cached_input_tokens'] = usage.get('cachedInputTokens', 0)
            run['api_usage']['uncached_input_tokens'] = run['api_usage']['input_tokens'] - (
                run['api_usage'].get('cached_input_tokens', 0))
        return {(r['task_id'], r['seed']): r for r in report['runs']}

    before, after = read(baseline), read(candidate)
    if set(before) != set(after):
        raise ValueError('Unmatched tasks or seeds')
    rows = []
    for key in before:
        a, b = before[key], after[key]
        for field in ['budget', 'docking', 'constraints', 'initial_ligand', 'target',
                      'min_improvement']:
            protocols = [json.loads((Path(r['output_directory']) / 'protocol.json').read_text())
                         for r in [a, b]]
            if protocols[0]['task'][field] != protocols[1]['task'][field]:
                raise ValueError(f'Unmatched {field}: {key}')
        for field in ['max_tool_calls', 'timeout_seconds', 'reasoning_effort']:
            if protocols[0]['task']['codex'][field] != protocols[1]['task']['codex'][field]:
                raise ValueError(f'Unmatched Codex budget/settings: {field}')
        models = [json.loads((Path(r['output_directory']) / 'codex_metadata.json').read_text())
                  ['model'] for r in [a, b]]
        if models[0] != models[1]:
            raise ValueError('Unmatched models')
        rows.append({'task_id': key[0], 'dataset': key[0].split('_')[0], 'seed': key[1],
                     'baseline': a, 'candidate': b,
                     'delta_improvement': b['improvement_kcal_mol'] - a['improvement_kcal_mol']
                     if a['improvement_kcal_mol'] is not None
                     and b['improvement_kcal_mol'] is not None else None})
    aggregates = []
    for dataset in sorted({r['dataset'] for r in rows}):
        group = [r for r in rows if r['dataset'] == dataset]
        result = {'dataset': dataset, 'n': len(group)}
        for label in ['baseline', 'candidate']:
            runs = [r[label] for r in group]
            improvements = [r['improvement_kcal_mol'] for r in runs
                            if r['improvement_kcal_mol'] is not None]
            result[label] = {
                'successes': sum(r['computational_success'] for r in runs),
                'completed': sum(r['status'] == 'completed' for r in runs),
                'mean_improvement_completed': mean(improvements) if improvements else None,
                'scored_runs': len(improvements),
                'docking_evaluations': sum(r['docking_evaluations'] for r in runs),
                'proposals': sum(r['proposals'] for r in runs),
                'tool_calls': sum(r['tool_calls'] for r in runs),
                'input_tokens': sum(r['api_usage']['input_tokens'] for r in runs),
                'cached_input_tokens': sum(r['api_usage'].get('cached_input_tokens', 0)
                                           for r in runs),
                'uncached_input_tokens': sum(r['api_usage']['uncached_input_tokens'] for r in runs),
                'output_tokens': sum(r['api_usage']['output_tokens'] for r in runs),
                'wall_seconds': sum(r['wall_seconds'] for r in runs),
                'failure_counts': dict(sum((Counter(r['failure_credit']['counts'])
                                            for r in runs), Counter())),
            }
        aggregates.append(result)
    return {'scope': 'Small validation pilot used for tuning; not independent test evidence',
            'aggregates': aggregates, 'pairs': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    write_json(args.output, report)
    print(json.dumps(report['aggregates'], indent=2))
