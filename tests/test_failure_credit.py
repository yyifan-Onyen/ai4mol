import json

import pytest

from ligand_opt.failure_credit import compile_memory, diagnose, load_memory


def test_attribution_uses_actual_parent_and_conserves_credit():
    records = [
        {'candidate_id': 'c0', 'smiles': 'C', 'status': 'ok', 'score': -5, 'is_initial': True},
        {'candidate_id': 'c1', 'smiles': 'CC', 'parent_smiles': 'C', 'status': 'ok', 'score': -7},
        {'candidate_id': 'c2', 'smiles': 'CCC', 'parent_smiles': 'CC', 'status': 'ok', 'score': -6},
        {'candidate_id': 'c3', 'status': 'duplicate', 'duplicate_of': 'c1'},
        {'candidate_id': 'c4', 'status': 'failed', 'error': 'timeout'},
    ]
    report = diagnose(records)
    assert report['counts'] == {'non_improving': 1, 'duplicate': 1, 'docking_failed': 1}
    assert sum(e['credit'] for e in report['events']) == pytest.approx(1)
    assert report['events'][0]['evidence']['parent_score'] == -7
    assert diagnose([])['repairs'] == []


def test_memory_rejects_reserved_and_validation_without_opt_in(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'protocol.json').write_text(json.dumps({'task': {'task_id': 'task'}}))
    split = tmp_path / 'split.json'
    for role in ['reserved', 'test', 'validation', 'unassigned']:
        split.write_text(json.dumps({'entries': [{'task_id': 'task', 'split': role}]}))
        with pytest.raises(ValueError, match='forbidden split'):
            compile_memory([run], split, tmp_path / 'memory.json')


def test_memory_deduplicates_candidate_events_and_runs(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'protocol.json').write_text(json.dumps({'task': {'task_id': 'task'}}))
    (run / 'summary.json').write_text(json.dumps({'method': 'greedy', 'status': 'completed'}))
    (run / 'trajectory.jsonl').write_text('\n'.join(json.dumps(r) for r in [
        {'candidate_id': 'c1', 'status': 'pending', 'smiles': 'PRIVATE_SMILES'},
        {'candidate_id': 'c1', 'status': 'failed', 'smiles': 'PRIVATE_SMILES'},
    ]))
    split = tmp_path / 'split.json'
    split.write_text(json.dumps({'entries': [{'task_id': 'task', 'split': 'validation'}]}))
    output = tmp_path / 'memory.json'
    memory = compile_memory([run, run], split, output, allow_validation=True)
    assert memory['validation_tuned']
    assert len(memory['sources']) == 1
    assert memory['rules'][0]['observations'] == 1
    assert 'PRIVATE_SMILES' not in output.read_text()
    assert load_memory(output)['sha256']
    with pytest.raises(ValueError, match='new file'):
        compile_memory([run], split, output, True)
