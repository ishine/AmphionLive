"""Checkpoint -> vLLM weight names and the streamed LoRA merge, on a tiny random Qwen3.5 (CPU)."""
import json

import pytest
import torch

from amphionlive_vllm import weights as W

transformers = pytest.importorskip('transformers')


def tiny_lm(dtype=torch.float32):
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        layer_types=['linear_attention'] * 3 + ['full_attention'], num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, tie_word_embeddings=False)
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).to(dtype)


def released_names(state):
    """The released MiMo layout: Qwen3_5ForConditionalGeneration (language_model prefix, a vision tower, MTP)."""
    out = [(k.replace('model.', 'model.language_model.', 1) if k.startswith('model.') else k, v)
           for k, v in state.items()]
    out += [('model.visual.blocks.0.attn.qkv.weight', torch.zeros(3, 3)), ('mtp.fc.weight', torch.zeros(2, 2))]
    return out


def adapters_for(lm, targets, rank=2):
    torch.manual_seed(1)
    params = dict(lm.named_parameters())
    out = {}
    for stem in targets:
        w = params[stem + '.weight']
        out[f'base_model.model.{stem}.lora_A.weight'] = torch.randn(rank, w.shape[1])
        out[f'base_model.model.{stem}.lora_B.weight'] = torch.randn(w.shape[0], rank)
    return out


TARGETS = ['model.layers.0.linear_attn.in_proj_qkv', 'model.layers.0.linear_attn.in_proj_z',
           'model.layers.3.self_attn.q_proj', 'model.layers.3.self_attn.v_proj', 'model.layers.1.mlp.gate_proj',
           'model.layers.2.mlp.down_proj']


def test_lm_name_maps_released_mimo_back_to_the_causal_lm_state_dict():
    lm = tiny_lm()
    state = lm.state_dict()
    mapped = {}
    for name, t in released_names(state):
        n = W.lm_name(name)
        if n is not None:
            mapped[n] = t
    assert set(mapped) == set(state)
    assert W.lm_name('model.visual.merger.norm.weight') is None and W.lm_name('mtp.fc.weight') is None
    with pytest.raises(ValueError):
        W.lm_name('encoder.layers.0.weight')


def test_every_lm_tensor_has_a_vllm_parameter_and_projections_are_packed():
    names = [W.vllm_param_name(n) for n in tiny_lm().state_dict()]
    assert ('model.layers.3.self_attn.qkv_proj.weight', 'k') in names
    assert ('model.layers.0.linear_attn.in_proj_qkvz.weight', 3) in names
    assert ('model.layers.0.linear_attn.in_proj_ba.weight', 1) in names
    assert ('model.layers.1.mlp.gate_up_proj.weight', 0) in names
    # unpacked tensors keep their names (vLLM loads them one-to-one)
    assert ('model.layers.0.linear_attn.A_log', None) in names
    assert ('lm_head.weight', None) in names


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_streamed_merge_matches_the_current_servers_merge(dtype):
    from amphionlive1.model import merge_lora
    lm = tiny_lm(dtype)
    adapters = adapters_for(lm, TARGETS)
    base = {k: v.clone() for k, v in lm.state_dict().items()}
    merge_lora(lm, adapters, 0.5)                       # the current server, in place
    expected = lm.state_dict()
    pairs = W.lora_pairs(adapters)
    got = dict(W.merge_lora_stream(released_names(base), pairs, 0.5))
    assert set(got) == set(expected)
    for k in expected:
        assert got[k].dtype == expected[k].dtype
        assert torch.equal(got[k], expected[k]), k
    for k in base:                                      # and the untouched tensors really are untouched
        if not any(k == t + '.weight' for t in TARGETS):
            assert torch.equal(got[k], base[k])


def test_peft_default_adapter_names_are_accepted():
    lm = tiny_lm()
    a = adapters_for(lm, TARGETS[:1])
    renamed = {k.replace('.lora_A.weight', '.lora_A.default.weight').replace('.lora_B.weight', '.lora_B.default.weight'): v
               for k, v in a.items()}
    assert set(W.lora_pairs(renamed)) == {TARGETS[0] + '.weight'}


def test_merge_rejects_adapters_without_a_base_tensor():
    lm = tiny_lm()
    pairs = W.lora_pairs(adapters_for(lm, TARGETS[:1]))
    pairs['model.layers.9.mlp.up_proj.weight'] = pairs[TARGETS[0] + '.weight']
    with pytest.raises(ValueError, match='do not match'):
        list(W.merge_lora_stream(lm.state_dict().items(), pairs, 1.0))


def test_merge_rejects_shape_mismatch_and_duplicates():
    lm = tiny_lm()
    state = lm.state_dict()
    pairs = {TARGETS[0] + '.weight': {'A': torch.zeros(2, 5), 'B': torch.zeros(7, 2)}}
    with pytest.raises(ValueError, match='B @ A'):
        list(W.merge_lora_stream(state.items(), pairs, 1.0))
    dup = [('model.norm.weight', torch.ones(32)), ('model.language_model.norm.weight', torch.ones(32))]
    with pytest.raises(ValueError, match='duplicate'):
        list(W.merge_lora_stream(dup, {}, 1.0))


def test_lora_pairs_validation():
    with pytest.raises(ValueError, match='unpaired'):
        W.lora_pairs({'base_model.model.model.layers.0.mlp.up_proj.lora_A.weight': torch.zeros(2, 4)})
    with pytest.raises(ValueError, match='unexpected'):
        W.lora_pairs({'base_model.model.model.layers.0.mlp.up_proj.lora_magnitude_vector': torch.zeros(4)})
    with pytest.raises(ValueError, match='compose'):
        W.lora_pairs({'base_model.model.model.layers.0.mlp.up_proj.lora_A.weight': torch.zeros(2, 4),
                      'base_model.model.model.layers.0.mlp.up_proj.lora_B.weight': torch.zeros(4, 3)})
    with pytest.raises(ValueError, match='does not load'):
        W.lora_pairs({'base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight': torch.zeros(2, 4),
                      'base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight': torch.zeros(4, 2)})
    assert W.lora_scale({'rank': 16, 'alpha': 32}) == 2.0
    with pytest.raises(ValueError):
        W.lora_scale({'rank': 0, 'alpha': 1})


def drained(items, seen):
    for item in items:
        seen.append(item[0])
        yield item


def test_lm_pt_checkpoint_replaces_the_served_base(tmp_path):
    lm = tiny_lm()
    torch.save(lm.state_dict(), tmp_path / 'lm.pt')
    served, seen = released_names({k: torch.zeros_like(v) for k, v in lm.state_dict().items()}), []
    got = dict(W.thinker_lm_weights(drained(served, seen), tmp_path, {'mimo_path': 'MiMo'}))
    assert len(seen) == len(served)                     # vLLM's iterator consumed
    assert all(torch.equal(got[k], v) for k, v in lm.state_dict().items())


def test_lora_checkpoint_merges_into_released_mimo(tmp_path):
    lm = tiny_lm()
    adapters = adapters_for(lm, TARGETS)
    torch.save(adapters, tmp_path / 'lora.pt')
    (tmp_path / 'duplex_config.json').write_text(json.dumps({'thinker_lora': {'rank': 2, 'alpha': 4}}))
    base = {k: v.clone() for k, v in lm.state_dict().items()}
    got = dict(W.thinker_lm_weights(iter(released_names(base)), tmp_path,
                                    {'mimo_path': 'MiMo', 'thinker_base': 'pretrained'}))
    from amphionlive1.model import merge_lora
    merge_lora(lm, adapters, 2.0)
    assert all(torch.equal(got[k], v) for k, v in lm.state_dict().items())


def test_lora_checkpoint_on_a_stage3_base_ignores_the_served_weights(tmp_path):
    lm = tiny_lm()
    stage3 = tmp_path / 'stage3'
    stage3.mkdir()
    torch.save(lm.state_dict(), stage3 / 'lm.pt')
    ckpt = tmp_path / 'ckpt'
    ckpt.mkdir()
    adapters = adapters_for(lm, TARGETS[:2])
    torch.save(adapters, ckpt / 'lora.pt')
    (ckpt / 'duplex_config.json').write_text(json.dumps({'thinker_lora': {'rank': 2, 'alpha': 2},
                                                         'init_from': str(stage3)}))
    served, seen = released_names({k: torch.full_like(v, 7.0) for k, v in lm.state_dict().items()}), []
    got = dict(W.thinker_lm_weights(drained(served, seen), ckpt, {'mimo_path': 'MiMo'}))
    assert len(seen) == len(served)
    from amphionlive1.model import merge_lora
    merge_lora(lm, adapters, 1.0)
    assert all(torch.equal(got[k], v) for k, v in lm.state_dict().items())


def test_checkpoint_without_lm_or_lora_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(W.thinker_lm_weights(iter([]), tmp_path, {'mimo_path': 'MiMo'}))


def test_head_weights_load_strictly_into_the_servers_modules(tmp_path):
    from torch import nn
    from amphionlive1.model import AudioProjector, UserChannelFusion
    torch.manual_seed(2)
    hidden = 32
    src = {'audio_proj': AudioProjector(16, hidden),
           'fusion': UserChannelFusion(hidden, dim=16, window_frames=6, num_heads=2, open_user_norm=True),
           'control_embedding': nn.Embedding(5, hidden), 'control_head': nn.Linear(hidden, 5)}
    torch.save(src['audio_proj'].state_dict(), tmp_path / 'audio_proj.pt')
    torch.save({'fusion': src['fusion'].state_dict(), 'control_embedding': src['control_embedding'].state_dict(),
                'control_head': src['control_head'].state_dict(), 'yield_audio_config': None},
               tmp_path / 'heads.pt')
    states = {}
    for name, t in W.head_weights(tmp_path):
        comp, local = W.route(name)
        states.setdefault(comp, {})[local] = t
    assert 'text_rms' in states['fusion']               # buffers travel too (V5 open_user_norm)
    dst = {'audio_proj': AudioProjector(16, hidden),
           'fusion': UserChannelFusion(hidden, dim=16, window_frames=6, num_heads=2, open_user_norm=True),
           'control_embedding': nn.Embedding(5, hidden), 'control_head': nn.Linear(hidden, 5)}
    for comp, module in dst.items():
        module.load_state_dict(states[comp], strict=True)
        for (k, a), (_, b) in zip(src[comp].state_dict().items(), module.state_dict().items()):
            assert torch.equal(a, b), (comp, k)


def test_heads_with_unknown_entries_are_refused():
    with pytest.raises(ValueError, match='unknown'):
        list(W.split_heads({'fusion': {}, 'bridge': {}}))
    with pytest.raises(ValueError):
        W.route('language_model.model.norm.weight')
