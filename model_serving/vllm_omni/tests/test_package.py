"""The served model directory: configs, links, the amphionlive section; registration without vLLM."""
import json
import py_compile
from pathlib import Path

import pytest
import torch

from amphionlive_vllm import THINKER_ARCH, package as P


def fake_mimo(root: Path) -> Path:
    d = root / 'MiMo-V2.6-Distill-Qwen-9B'
    d.mkdir()
    (d / 'config.json').write_text(json.dumps({'architectures': ['Qwen3_5ForConditionalGeneration'],
                                               'model_type': 'qwen3_5', 'text_config': {'hidden_size': 4096}}))
    for name in ('model-00001-of-00002.safetensors', 'model.safetensors.index.json', 'tokenizer.json',
                 'tokenizer_config.json', 'chat_template.jinja'):
        (d / name).write_text('x')
    (d / 'README.md').write_text('not linked')
    return d


def fake_checkpoint(root: Path, *, lora=True) -> Path:
    c = root / 'checkpoint-9000'
    c.mkdir()
    torch.save({}, c / 'audio_proj.pt')
    torch.save({}, c / 'heads.pt')
    meta = {'speech_delay_frames': 3, 'fused_call_after_reply': True}
    if lora:
        torch.save({}, c / 'lora.pt')
        meta.update(thinker_lora={'rank': 64, 'alpha': 128, 'dropout': 0.05}, init_from='/train/asr-lora')
    else:
        torch.save({}, c / 'lm.pt')
    (c / 'duplex_config.json').write_text(json.dumps(meta))
    # what the v42 release's train_config.yaml says; the live launch overrides speech_delay_frames with 0
    (c / 'train_config.yaml').write_text('header_frames: 0\ntalker_number_words: true\nspeech_delay_frames: 1\n')
    return c


def test_build_links_mimo_and_writes_the_stage_configs(tmp_path):
    mimo, ckpt = fake_mimo(tmp_path), fake_checkpoint(tmp_path)
    dots = tmp_path / 'dots.tts-soar'
    dots.mkdir()
    out = tmp_path / 'served'
    cfg = {'att_context_size': [56, 1], 'fusion_window_frames': 38, 'thinker_base': 'pretrained'}
    root = P.build(out, mimo_path=mimo, checkpoint=ckpt, encoder_path=tmp_path / 'enc.nemo', dots_path=dots, cfg=cfg)
    assert root['model_type'] == 'amphionlive1' and json.loads((out / 'config.json').read_text()) == root
    t = json.loads((out / 'thinker/config.json').read_text())
    assert t['architectures'] == [THINKER_ARCH] and t['text_config'] == {'hidden_size': 4096}
    a = t['amphionlive']
    assert a['checkpoint'] == str(ckpt) and a['thinker_weights'] == 'lora.pt'
    assert a['thinker_lora'] == {'rank': 64, 'alpha': 128} and a['thinker_base'] == 'pretrained'
    assert a['call_after_reply'] is True and a['att_context_size'] == [56, 1]
    # run settings as batched_server resolves them (train_config.yaml), not duplex_config.json's 3
    assert (a['speech_delay_frames'], a['header_frames'], a['talker_number_words']) == (1, 0, True)
    assert a['run_settings_source'].endswith('train_config.yaml')
    assert a['mimo_path'] == str(mimo)
    assert (out / 'thinker/model-00001-of-00002.safetensors').resolve() == (mimo / 'model-00001-of-00002.safetensors')
    assert (out / 'thinker/chat_template.jinja').is_symlink() and not (out / 'thinker/README.md').exists()
    assert (out / 'talker').resolve() == dots.resolve()
    # building again over the same links is fine (idempotent)
    P.build(out, mimo_path=mimo, checkpoint=ckpt, encoder_path=tmp_path / 'enc.nemo', dots_path=dots, cfg=cfg)


def test_run_settings_follow_the_live_launch_flags(tmp_path):
    # 11-28: the packaged config said speech_delay_frames 1 while 8767 runs with --speech-delay-frames 0.
    ckpt = fake_checkpoint(tmp_path)
    run = P.run_section({}, ckpt, speech_delay_frames='0')
    assert (run['speech_delay_frames'], run['header_frames'], run['talker_number_words']) == (0, 0, True)
    assert 'command line (speech_delay_frames)' in run['run_settings_source']
    a = P.amphion_section({}, ckpt, tmp_path / 'e.nemo', tmp_path / 'MiMo', run=run)
    assert a['speech_delay_frames'] == 0
    (ckpt / 'serving.yaml').write_text('speech_delay_frames: 2\n')       # a bundle override, below the flag
    assert P.run_section({}, ckpt)['speech_delay_frames'] == 2
    assert P.run_section({}, ckpt, speech_delay_frames='0')['speech_delay_frames'] == 0
    with pytest.raises(ValueError):
        P.run_section({}, ckpt, speech_delay_frames='3')
    with pytest.raises(TypeError):
        P.run_section({}, ckpt, ode_steps='10')


def test_without_train_config_the_model_yaml_decides(tmp_path):
    ckpt = fake_checkpoint(tmp_path)
    (ckpt / 'train_config.yaml').unlink()
    assert P.run_section({'speech_delay_frames': 1}, ckpt)['speech_delay_frames'] == 1
    assert P.run_section({}, ckpt)['speech_delay_frames'] == 2              # batched_server's default


def test_cli_passes_the_run_flags(tmp_path):
    mimo, ckpt = fake_mimo(tmp_path), fake_checkpoint(tmp_path)
    cfg_dir = tmp_path / 'model_serving' / 'config'
    cfg_dir.mkdir(parents=True)
    (cfg_dir / 'model.yaml').write_text(f'mimo_path: {mimo}\nencoder_path: {tmp_path / "enc.nemo"}\n')
    out = tmp_path / 'served'
    P.main(['--config', str(cfg_dir / 'model.yaml'), '--checkpoint', str(ckpt), '--out', str(out),
            '--speech-delay-frames', '0'])
    assert json.loads((out / 'thinker/config.json').read_text())['amphionlive']['speech_delay_frames'] == 0


def test_full_lm_checkpoint_needs_no_lora_settings(tmp_path):
    a = P.amphion_section({}, fake_checkpoint(tmp_path, lora=False), tmp_path / 'e.nemo', tmp_path / 'MiMo')
    assert a['thinker_weights'] == 'lm.pt' and 'thinker_lora' not in a


def test_incomplete_checkpoints_are_refused(tmp_path):
    ckpt = fake_checkpoint(tmp_path)
    (ckpt / 'heads.pt').unlink()
    with pytest.raises(FileNotFoundError, match='heads.pt'):
        P.amphion_section({}, ckpt, tmp_path / 'e.nemo', tmp_path / 'MiMo')
    (ckpt / 'lora.pt').unlink()
    with pytest.raises(FileNotFoundError, match='neither'):
        P.amphion_section({}, ckpt, tmp_path / 'e.nemo', tmp_path / 'MiMo')


def test_a_foreign_file_in_the_way_is_not_overwritten(tmp_path):
    mimo, ckpt = fake_mimo(tmp_path), fake_checkpoint(tmp_path)
    out = tmp_path / 'served'
    (out / 'thinker').mkdir(parents=True)
    (out / 'thinker/tokenizer.json').write_text('mine')
    with pytest.raises(FileExistsError):
        P.build(out, mimo_path=mimo, checkpoint=ckpt, encoder_path=tmp_path / 'e.nemo', dots_path=None, cfg={})


def test_root_config_round_trips_through_transformers(tmp_path):
    pytest.importorskip('transformers')
    import amphionlive_vllm
    from transformers import AutoConfig
    amphionlive_vllm.register()                    # no vLLM here: registers the config and returns
    amphionlive_vllm.register()                    # idempotent
    (tmp_path / 'config.json').write_text(json.dumps(P.root_config({'checkpoint': '/c'})))
    cfg = AutoConfig.from_pretrained(tmp_path)
    assert cfg.model_type == 'amphionlive1' and cfg.thinker_subdir == 'thinker' and cfg.checkpoint == '/c'


@pytest.mark.parametrize('module', ['thinker', 'duplex', 'pipeline'])
def test_gpu_only_modules_compile(module):
    # They import vLLM / vLLM-Omni and run on the GPU node; here only their syntax is checked.
    py_compile.compile(str(Path(P.__file__).with_name(f'{module}.py')), doraise=True)
