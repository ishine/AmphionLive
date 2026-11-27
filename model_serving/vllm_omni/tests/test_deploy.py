"""Deploy-config generation: memory budget, stage shares, the checked-in YAML."""
import pytest
import yaml

from amphionlive_vllm import deploy as D


def test_mimo_cache_geometry_matches_batched_thinker():
    shape = D.ThinkerShape.from_text_config(D.MIMO_TEXT_CONFIG)
    assert (shape.full_layers, shape.linear_layers) == (8, 24)
    # docs/models/amphionlive1/batched-engine.md: "每行 max-slots x 32 KiB + 48 MiB" (48 MiB of fp32 delta state;
    # the bf16 conv tails add 1.1 MiB)
    assert shape.kv_bytes_per_slot() == 32 * 1024
    assert 48 * D.MIB <= shape.linear_state_bytes() < 50 * D.MIB


def test_budget_for_sixteen_sessions():
    b = D.thinker_budget_gib(D.DeployParams())
    assert b['kv_cache'] == pytest.approx(8.0)          # 16 x 16384 x 32 KiB
    assert b['total'] == pytest.approx(sum(v for k, v in b.items() if k != 'total'))
    assert 33 < b['total'] < 34


def test_shares_round_up_and_fit():
    p = D.DeployParams()
    thinker = D.stage_shares(p, 'thinker')
    full = D.stage_shares(p, 'full')
    assert thinker[0] == full[0] and thinker[0] * p.gpu_gib >= D.thinker_budget_gib(p)['total']
    assert full[1] * p.gpu_gib >= p.talker_gib
    assert sum(full.values()) <= p.max_total_fraction


def test_too_many_sessions_for_the_card_is_refused():
    with pytest.raises(ValueError, match='lower max_sessions'):
        D.stage_shares(D.DeployParams(gpu_gib=44.0, max_sessions=32), 'full')
    with pytest.raises(ValueError):
        D.DeployParams(max_sessions=0)
    with pytest.raises(ValueError, match='unknown profile'):
        D.stage_shares(D.DeployParams(), 'tts')


def test_stage0_engine_settings_the_frame_loop_needs():
    cfg = D.build(D.DeployParams(max_sessions=8), 'thinker')
    assert cfg['session_mode'] == 'duplex' and cfg['duplex_session']['max_sessions'] == 8
    (s0,) = cfg['stages']
    assert s0['max_num_seqs'] == 8
    assert s0['mamba_ssm_cache_dtype'] == 'float32'
    assert s0['enable_prefix_caching'] is False
    assert s0['async_scheduling'] is False
    assert s0['default_sampling_params'] == {'temperature': 0.0, 'max_tokens': 1, 'ignore_eos': True, 'seed': 0}
    assert s0['max_num_batched_tokens'] >= s0['max_num_seqs']
    assert 'output_connectors' not in s0


def test_full_profile_wires_stage0_to_stage1():
    cfg = D.build(D.DeployParams(), 'full')
    s0, s1 = cfg['stages']
    conn = s0['output_connectors']['to_stage_1']
    assert s1['input_connectors']['from_stage_0'] == conn and conn in cfg['connectors']
    assert cfg['async_chunk'] is True and cfg['pipeline'] == 'amphionlive1_speech'


def test_reads_the_released_mimo_config_shape():
    released = dict(D.MIMO_TEXT_CONFIG, layer_types=list(D.MIMO_TEXT_CONFIG['layer_types']))
    released['layer_types'][0] = 'sliding_attention'
    with pytest.raises(ValueError):
        D.ThinkerShape.from_text_config(released)


@pytest.mark.parametrize('name', sorted(D.CHECKED_IN))
def test_checked_in_yaml_is_the_generated_one(name):
    params, profile = D.CHECKED_IN[name]
    text = (D.DEPLOY_DIR / name).read_text()
    assert text == D.render(params, profile), 'run: python -m amphionlive_vllm.deploy'
    assert yaml.safe_load(text) == D.build(params, profile)


def test_cli_writes_one_config(tmp_path):
    out = tmp_path / 'x.yaml'
    D.main(['--max-sessions', '4', '--profile', 'thinker', '--out', str(out)])
    assert yaml.safe_load(out.read_text())['stages'][0]['max_num_seqs'] == 4
