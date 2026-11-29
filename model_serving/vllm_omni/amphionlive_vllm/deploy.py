"""vLLM-Omni deploy configs (``--deploy-config``) for AmphionLive, generated from a memory budget (no vLLM import).

    python -m amphionlive_vllm.deploy                    # rewrite the checked-in deploy/*.yaml
    python -m amphionlive_vllm.deploy --gpu-gib 79 --max-sessions 8 --profile thinker --out /tmp/x.yaml

Two profiles:

- ``thinker``: stage 0 only (listen + write: text, yield and the hidden states, no speech). This is what the first GPU
  session runs to check the vLLM Thinker against ``BatchedThinker`` frame by frame.
- ``full``: stage 0 -> stage 1 (dots.tts talker with the streaming AudioVAE vocoder in the same stage). Stage 1's model
  class is Phase 2; the config is here so its memory share and connector wiring are reviewed with the rest.

Every stage of a vLLM-Omni deployment is its own engine with its own ``gpu_memory_utilization`` (a fraction of the whole
card, weights included), so the shares are computed, not guessed: ``budget_gib / gpu_gib``, rounded up to 0.01.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

GIB = 1024 ** 3
MIB = 1024 ** 2

# MiMo-V2.6-Distill-Qwen-9B text_config (huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/config.json); the
# packaged thinker/config.json is the source of truth on the GPU node, ``ThinkerShape.from_text_config`` reads it.
MIMO_TEXT_CONFIG = {
    'hidden_size': 4096, 'num_hidden_layers': 32, 'full_attention_interval': 4,
    'num_attention_heads': 16, 'num_key_value_heads': 4, 'head_dim': 256,
    'linear_num_key_heads': 16, 'linear_num_value_heads': 32, 'linear_key_head_dim': 128, 'linear_value_head_dim': 128,
    'linear_conv_kernel_dim': 4, 'mamba_ssm_dtype': 'float32',
    'layer_types': (['linear_attention'] * 3 + ['full_attention']) * 8,
}

FRAME_MS = 80
INPUT_SAMPLE_RATE = 16000
FRAME_SAMPLES = INPUT_SAMPLE_RATE * FRAME_MS // 1000      # 1280: one append = one Thinker step


@dataclass(frozen=True)
class ThinkerShape:
    full_layers: int
    linear_layers: int
    kv_heads: int
    head_dim: int
    k_heads: int
    v_heads: int
    k_dim: int
    v_dim: int
    conv_kernel: int

    @classmethod
    def from_text_config(cls, c: dict) -> 'ThinkerShape':
        types = list(c['layer_types'])
        if len(types) != int(c['num_hidden_layers']) or set(types) - {'full_attention', 'linear_attention'}:
            raise ValueError('layer_types must list full_attention / linear_attention for every layer')
        return cls(full_layers=types.count('full_attention'), linear_layers=types.count('linear_attention'),
                   kv_heads=int(c['num_key_value_heads']), head_dim=int(c['head_dim']),
                   k_heads=int(c['linear_num_key_heads']), v_heads=int(c['linear_num_value_heads']),
                   k_dim=int(c['linear_key_head_dim']), v_dim=int(c['linear_value_head_dim']),
                   conv_kernel=int(c['linear_conv_kernel_dim']))

    def kv_bytes_per_slot(self, dtype_bytes: int = 2) -> int:
        """K and V of every full-attention layer for one 80 ms slot (32 KiB for MiMo, as ``BatchedThinker``)."""
        return 2 * self.full_layers * self.kv_heads * self.head_dim * dtype_bytes

    def linear_state_bytes(self, ssm_bytes: int = 4, conv_bytes: int = 2) -> int:
        """Per-session gated-delta state (fp32, as transformers and ``BatchedThinker`` keep it) plus the causal-conv tail."""
        conv_dim = 2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim
        per_layer = self.v_heads * self.k_dim * self.v_dim * ssm_bytes + conv_dim * (self.conv_kernel - 1) * conv_bytes
        return self.linear_layers * per_layer


@dataclass(frozen=True)
class DeployParams:
    gpu_gib: float = 79.0                 # usable memory of one 80 GB card (H100/H800/A100 80G report ~79.2 GiB)
    max_sessions: int = 16                # concurrent conversations (= stage-0 max_num_seqs)
    max_slots: int = 16384                # per-session Thinker positions (80 ms each + prompt/inserts): ~21 min
    prefill_chunk: int = 256              # prompt / insert tokens per engine step, as batched_server --prefill-chunk
    # Measured on the current server (model_serving/README.md, docs/models/amphionlive1/batched-engine.md 6.2):
    thinker_weights_gib: float = 18.0     # MiMo 9B bf16 (lm.pt ~18 GB)
    encoder_gib: float = 2.5              # Nemotron 0.6B streaming encoder + per-session caches (fp32 weights)
    heads_gib: float = 0.3                # audio_proj, fusion, yield heads
    thinker_overhead_gib: float = 4.0     # CUDA graphs, activations, sampler; vLLM's profile run claims this
    talker_gib: float = 13.0              # in-process dots.tts + stream vocoder today (~13 GB per talker)
    max_total_fraction: float = 0.92      # leave room for the CUDA context of each stage process and fragmentation
    text_config: dict = field(default_factory=lambda: dict(MIMO_TEXT_CONFIG))

    def __post_init__(self):
        if self.max_sessions < 1 or self.max_slots < 1 or self.prefill_chunk < 1:
            raise ValueError('max_sessions, max_slots and prefill_chunk must be positive')


def thinker_budget_gib(p: DeployParams) -> dict[str, float]:
    shape = ThinkerShape.from_text_config(p.text_config)
    kv = p.max_sessions * p.max_slots * shape.kv_bytes_per_slot() / GIB
    linear = p.max_sessions * shape.linear_state_bytes() / GIB
    parts = {'weights': p.thinker_weights_gib, 'encoder': p.encoder_gib, 'heads': p.heads_gib,
             'kv_cache': kv, 'linear_state': linear, 'overhead': p.thinker_overhead_gib}
    parts['total'] = sum(parts.values())
    return parts


def _share(gib: float, gpu_gib: float) -> float:
    return math.ceil(gib / gpu_gib * 100) / 100


def stage_shares(p: DeployParams, profile: str) -> dict[int, float]:
    shares = {0: _share(thinker_budget_gib(p)['total'], p.gpu_gib)}
    if profile == 'full':
        shares[1] = _share(p.talker_gib, p.gpu_gib)
    elif profile != 'thinker':
        raise ValueError(f'unknown profile {profile!r} (thinker | full)')
    total = sum(shares.values())
    if total > p.max_total_fraction:
        raise ValueError(f'{profile}: stages need {total:.2f} of {p.gpu_gib} GiB (> {p.max_total_fraction}); '
                         'lower max_sessions / max_slots or use a bigger GPU')
    return shares


def build(p: DeployParams, profile: str = 'thinker') -> dict:
    shares = stage_shares(p, profile)
    full = profile == 'full'
    thinker = {
        'stage_id': 0,
        'max_num_seqs': p.max_sessions,
        'gpu_memory_utilization': shares[0],
        'max_model_len': p.max_slots,
        # one decode row per session plus one prefill chunk (system prompt, typed text, agent notices) per step
        'max_num_batched_tokens': p.prefill_chunk + p.max_sessions,
        'enforce_eager': False,
        'trust_remote_code': True,
        # The fusion window and yield-head history are model-owned per-request state that vLLM's prefix cache does
        # not snapshot; a prefix hit would skip them. Shared system prompts come back as a model-side snapshot (Phase 2).
        'enable_prefix_caching': False,
        # BatchedThinker and transformers keep the gated-delta state in fp32 (MiMo config: mamba_ssm_dtype float32).
        'mamba_ssm_cache_dtype': 'float32',
        # The next frame's input depends on this frame's output (pad / im_start / yield): no overlap of steps.
        'async_scheduling': False,
        'devices': '0',
        'default_sampling_params': {'temperature': 0.0, 'max_tokens': 1, 'ignore_eos': True, 'seed': 0},
    }
    out = {
        # the Phase-2 pipeline (two stages) registers as amphionlive1_speech
        'pipeline': 'amphionlive1_speech' if full else 'amphionlive1',
        'session_mode': 'duplex',
        # vLLM-Omni's startup warmup holds every client until it sees response.output_audio.delta (up to 150 s);
        # the thinker profile writes no audio, so it would always hold them that long. Only the full profile warms up.
        'duplex_session': {'max_sessions': p.max_sessions, 'idle_ttl_s': 300, 'warmup_frames': 2 if full else 0},
    }
    if full:
        out['async_chunk'] = True
        out['connectors'] = {'connector_of_shared_memory': {'name': 'SharedMemoryConnector', 'extra': {
            # one connector chunk per Thinker frame: the text token, its hidden state (for the bridge) and frame flags
            'codec_chunk_frames': 1,
            'connector_get_sleep_s': 0.002,
            'connector_get_max_wait_first_chunk': 3000,
            'connector_get_max_wait': 300,
        }}}
        thinker['output_connectors'] = {'to_stage_1': 'connector_of_shared_memory'}
    out['stages'] = [thinker]
    if full:
        out['stages'].append({
            'stage_id': 1,
            # dots patches (160 ms) for every speaking session; the DiT/FM head and vocoder run inside the stage
            'max_num_seqs': p.max_sessions,
            'gpu_memory_utilization': shares[1],
            'max_model_len': 4096,
            'enforce_eager': False,
            'trust_remote_code': True,
            'enable_prefix_caching': False,
            'async_scheduling': False,
            'devices': '0',
            'input_connectors': {'from_stage_0': 'connector_of_shared_memory'},
            'default_sampling_params': {'max_tokens': 4096},
        })
    return out


def header(p: DeployParams, profile: str) -> str:
    b = thinker_budget_gib(p)
    lines = [
        f'# AmphionLive-V1 on vLLM-Omni, ONE GPU, profile "{profile}". GENERATED by `python -m amphionlive_vllm.deploy`;',
        '# edit DeployParams there, not this file (tests/test_deploy.py checks they agree).',
        '#   vllm serve <packaged model dir> --omni --deploy-config <this file>',
        f'# Budget for {p.gpu_gib:g} GiB, {p.max_sessions} sessions x {p.max_slots} slots: Thinker stage '
        f'{b["total"]:.1f} GiB (weights {b["weights"]:g}, encoder {b["encoder"]:g}, heads {b["heads"]:g}, '
        f'KV {b["kv_cache"]:.1f}, gated-delta {b["linear_state"]:.2f}, overhead {b["overhead"]:g})'
        + (f', talker stage {p.talker_gib:g} GiB.' if profile == 'full' else '.'),
    ]
    if profile == 'full':
        lines.append('# Stage 1 (AmphionLiveDotsTalker) is Phase 2: this profile does not start until it exists.')
    return '\n'.join(lines) + '\n'


def render(p: DeployParams, profile: str) -> str:
    return header(p, profile) + yaml.safe_dump(build(p, profile), sort_keys=False, default_flow_style=False)


DEPLOY_DIR = Path(__file__).resolve().parent / 'deploy'
CHECKED_IN = {
    'amphionlive1_thinker_1gpu.yaml': (DeployParams(), 'thinker'),
    'amphionlive1_1gpu.yaml': (DeployParams(), 'full'),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--gpu-gib', type=float)
    ap.add_argument('--max-sessions', type=int)
    ap.add_argument('--max-slots', type=int)
    ap.add_argument('--profile', choices=('thinker', 'full'))
    ap.add_argument('--out', type=Path, help='write one config here instead of rewriting deploy/*.yaml')
    a = ap.parse_args(argv)
    if a.out is None:
        for name, (p, profile) in CHECKED_IN.items():
            (DEPLOY_DIR / name).write_text(render(p, profile))
            print(f'wrote {DEPLOY_DIR / name}')
        return
    kw = {k: v for k, v in (('gpu_gib', a.gpu_gib), ('max_sessions', a.max_sessions), ('max_slots', a.max_slots))
          if v is not None}
    a.out.write_text(render(DeployParams(**kw), a.profile or 'thinker'))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
