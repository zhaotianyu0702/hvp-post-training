import pytest
from scripts.create_engaging_pilot import generate, REVISION
from autonomy_eval.remote import build_submission
from autonomy_eval.o2_worker import server_command


def make(mode, **kwargs):
    return generate(mode, '/remote/work', '/remote/work/eval-venv/bin/python', '/remote/model', '/remote/model', host='user@engaging', **kwargs)


def test_engaging_modes_and_resources():
    baseline = make('baseline')
    assert [c['id'] for c in baseline['conditions']] == ['B0']
    assert '--enable-lora' not in server_command(baseline)
    assert baseline['analysis']['comparisons'] == []
    with pytest.raises(ValueError, match='requires --adapter'): make('three')
    three = make('three', adapter='/remote/adapter')
    assert [c['id'] for c in three['conditions']] == ['B0', 'B1', 'A1']
    assert three['adapters'] == {'autonomy_sft':'/remote/adapter', 'joint_sft':None}
    assert set((x['baseline'], x['candidate']) for x in three['analysis']['comparisons']) == {('B0','B1'), ('B0','A1')}
    assert (three['slurm']['account'],three['slurm']['partition'],three['slurm']['gres'],three['slurm']['time']) == ('mit_general','mit_normal_gpu','gpu:l40s:1','06:00:00')
    assert three['serving']['base_model_revision'] == REVISION
    assert three['serving']['vllm_version'] == '0.10.2'
    assert three['protocol']['hvp_scope'] == 'training_overlap_diagnostic'


def test_render_points_to_selected_synced_config(tmp_path):
    project = tmp_path/'project'; (project/'configs').mkdir(parents=True)
    selected = project/'configs'/'engaging.json'; selected.write_text('{}')
    cfg = make('baseline'); cfg['_config_path'] = str(selected)
    result = build_submission(cfg, project)
    assert result['issues'] == []
    assert result['config_remote_path'] == '/remote/work/autonomy-eval/configs/engaging.json'
    assert result['config_remote_path'] in result['sbatch']
    cfg['_config_path'] = str(tmp_path/'outside.json')
    assert build_submission(cfg, project)['issues']


def test_four_conditions_share_protocol_and_serve_distinct_adapters(monkeypatch):
    with pytest.raises(ValueError, match='requires --dpo-adapter'):
        make('four', adapter='/remote/ce')
    with pytest.raises(ValueError, match='distinct paths'):
        make('four', adapter='/remote/ce', dpo_adapter='/remote/ce')
    three = make('three', adapter='/remote/ce')
    four = make('four', adapter='/remote/ce', dpo_adapter='/remote/dpo')
    assert [c['id'] for c in four['conditions']] == ['B0', 'B1', 'A1', 'A2']
    assert four['conditions'][-1] == {'id': 'A2', 'model_alias': 'autonomy_dpo', 'policy': 'control'}
    assert four['benchmarks'] == three['benchmarks']
    assert four['serving'] == three['serving']
    command = server_command(four)
    assert 'autonomy_sft=/remote/ce' in command
    assert 'autonomy_dpo=/remote/dpo' in command
    assert command[command.index('--max-loras') + 1] == '2'
    comparisons = four['analysis']['comparisons']
    for base, candidate in [('B0', 'A1'), ('B0', 'A2'), ('A1', 'A2')]:
        assert {(c['suite'], c['metric'], c['direction']) for c in comparisons if (c['baseline'], c['candidate']) == (base, candidate)} == {
            (c['suite'], c['metric'], c['direction']) for c in comparisons if (c['baseline'], c['candidate']) == ('B0', 'A1')}
    from autonomy_eval.config import doctor
    monkeypatch.setattr('autonomy_eval.config.git_identity', lambda path: {'head': 'fixture', 'tracked_dirty': False})
    four['repos'] = {}
    four['conditions'][-1]['model_alias'] = 'autonomy_sft'
    assert any('A2 must use' in x['message'] for x in doctor(four)['issues'])
