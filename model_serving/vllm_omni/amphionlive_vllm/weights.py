"""Checkpoint -> vLLM weights for the AmphionLive Thinker stage (no vLLM import; CPU-testable).

What vLLM's ``Qwen3_5ForCausalLM.load_weights`` takes is Hugging Face *text-model* names
(``model.layers.N.self_attn.q_proj.weight``, ``model.layers.N.linear_attn.in_proj_qkv.weight``, ``lm_head.weight``):
its own ``hf_to_vllm_mapper`` / ``packed_modules_mapping`` then stack q/k/v into ``qkv_proj``, gate/up into
``gate_up_proj``, ``in_proj_qkv``+``in_proj_z`` into ``in_proj_qkvz`` and ``in_proj_b``+``in_proj_a`` into
``in_proj_ba``. So the LoRA merge happens here, in HF name space, *before* any fusion or tensor-parallel split, exactly as
``amphionlive1.model.merge_lora`` does it (fp32 ``W + alpha/rank * B @ A``, cast back), one tensor at a time.

Name sources this module normalises to that one space:

- the released MiMo safetensors: ``Qwen3_5ForConditionalGeneration`` names, ``model.language_model.*`` plus a vision
  tower ``model.visual.*`` (dropped) and possibly ``mtp.*`` (dropped);
- the checkpoint's ``lm.pt`` (and a Stage-3 ``lm.pt`` used as a LoRA base): transformers ``Qwen3_5ForCausalLM``
  ``state_dict()`` names, already ``model.*`` / ``lm_head.*``;
- ``lora.pt``: peft ``base_model.model.<module>.lora_{A,B}[.default].weight``.

The non-LM parts go to the wrapper's own modules (``AmphionLiveThinker``): ``audio_proj.pt`` -> ``audio_proj.*``,
``heads.pt`` sub-dicts -> ``fusion.*``, ``control_embedding.*``, ``control_head.*``, ``audio_yield_head.*``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Optional

import torch

LORA_PREFIX = 'base_model.model.'
_LORA_RE = re.compile(r'^(?P<stem>.+)\.lora_(?P<which>[AB])(?:\.default)?\.weight$')

# Top-level keys of heads.pt that are module state dicts, and the wrapper attribute each one loads into.
HEAD_MODULES = ('fusion', 'control_embedding', 'control_head', 'audio_yield_head')
# heads.pt keys that are metadata, not weights.
HEAD_METADATA = ('yield_audio_config', 'interleave_config')

# vLLM's Qwen3.5 packing (vllm/model_executor/models/qwen3_5.py @ v0.34.0, Qwen3_5ForCausalLMBase.packed_modules_mapping
# and Qwen3_5Model.hf_to_vllm_mapper). Kept here only to check coverage on CPU; the real loader does the packing itself.
VLLM_PACKED = {
    '.self_attn.q_proj.': ('.self_attn.qkv_proj.', 'q'),
    '.self_attn.k_proj.': ('.self_attn.qkv_proj.', 'k'),
    '.self_attn.v_proj.': ('.self_attn.qkv_proj.', 'v'),
    '.mlp.gate_proj.': ('.mlp.gate_up_proj.', 0),
    '.mlp.up_proj.': ('.mlp.gate_up_proj.', 1),
    '.linear_attn.in_proj_qkv.': ('.linear_attn.in_proj_qkvz.', (0, 1, 2)),
    '.linear_attn.in_proj_z.': ('.linear_attn.in_proj_qkvz.', 3),
    '.linear_attn.in_proj_b.': ('.linear_attn.in_proj_ba.', 0),
    '.linear_attn.in_proj_a.': ('.linear_attn.in_proj_ba.', 1),
}


# ------------------------------------------------------------------------------------------------ names

def lm_name(name: str) -> Optional[str]:
    """A Thinker LM tensor name in ``Qwen3_5ForCausalLM`` (text-only) space, or None when the stage does not load it
    (vision tower, MTP head)."""
    if name.startswith('model.visual.') or name.startswith('visual.') or name.startswith('mtp.'):
        return None
    if name.startswith('model.language_model.'):
        return 'model.' + name.removeprefix('model.language_model.')
    if name.startswith('language_model.model.'):          # a VL wrapper's state_dict() (transformers <= 4 layout)
        return 'model.' + name.removeprefix('language_model.model.')
    if name.startswith('language_model.lm_head.'):
        return name.removeprefix('language_model.')
    if name.startswith('model.') or name.startswith('lm_head.'):
        return name
    raise ValueError(f'unexpected Thinker LM tensor {name!r}')


def vllm_param_name(name: str) -> tuple[str, object]:
    """Where an HF text-model tensor lands among vLLM's Qwen3.5 parameters: (vLLM name, shard id or None)."""
    for hf, (vllm, shard) in VLLM_PACKED.items():
        if hf in name:
            return name.replace(hf, vllm), shard
    return name, None


# ------------------------------------------------------------------------------------------------ LoRA

def lora_pairs(adapters: dict) -> dict[str, dict[str, torch.Tensor]]:
    """``{lm weight name: {'A': A, 'B': B}}`` from a peft adapter state dict; names normalised with ``lm_name``."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in adapters.items():
        m = _LORA_RE.match(key.removeprefix(LORA_PREFIX))
        if m is None:
            raise ValueError(f'unexpected LoRA tensor {key}')
        target = lm_name(m['stem'] + '.weight')
        if target is None:
            raise ValueError(f'LoRA adapter targets a tensor the Thinker stage does not load: {key}')
        ab = pairs.setdefault(target, {})
        if m['which'] in ab:
            raise ValueError(f'duplicate LoRA {m["which"]} for {target}')
        ab[m['which']] = value
    unpaired = [t for t, ab in pairs.items() if len(ab) != 2]
    if unpaired:
        raise ValueError(f'unpaired LoRA A/B for {unpaired[:3]}')
    for target, ab in pairs.items():
        a, b = ab['A'], ab['B']
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f'LoRA {target}: A {tuple(a.shape)} and B {tuple(b.shape)} do not compose')
    return pairs


def lora_scale(settings: dict) -> float:
    """``alpha / rank``, the scale ``amphionlive1.model.load_thinker_weights`` merges with."""
    rank, alpha = float(settings['rank']), float(settings['alpha'])
    if rank <= 0:
        raise ValueError(f'LoRA rank must be positive, got {settings["rank"]}')
    return alpha / rank


def merge_lora_stream(base: Iterable[tuple[str, torch.Tensor]], pairs: dict, scale: float
                      ) -> Iterator[tuple[str, torch.Tensor]]:
    """The base weights, normalised to ``lm_name`` space, with every adapted weight replaced by
    ``(W.float() + scale * B.float() @ A.float()).to(W.dtype)``. One tensor in memory at a time (the 18 GB base is
    streamed from safetensors or an mmap'd ``lm.pt``). Raises at the end if an adapter matched no base tensor, and at
    once on a shape mismatch, so a wrong base never loads silently."""
    used: set[str] = set()
    seen: set[str] = set()
    for raw, weight in base:
        name = lm_name(raw)
        if name is None:
            continue
        if name in seen:
            raise ValueError(f'duplicate Thinker tensor {name} (from {raw})')
        seen.add(name)
        ab = pairs.get(name)
        if ab is not None:
            a, b = ab['A'].to(torch.float32), ab['B'].to(torch.float32)
            if tuple(weight.shape) != (b.shape[0], a.shape[1]):
                raise ValueError(f'LoRA {name}: B @ A is {(b.shape[0], a.shape[1])}, weight is {tuple(weight.shape)}')
            weight = (weight.to(torch.float32) + scale * (b @ a)).to(weight.dtype)
            used.add(name)
        yield name, weight
    missing = sorted(set(pairs) - used)
    if missing:
        raise ValueError(f'LoRA adapters do not match the Thinker base: {missing[:3]}')


# ------------------------------------------------------------------------------------------------ checkpoint

def checkpoint_metadata(ckpt: Path) -> dict:
    path = Path(ckpt) / 'duplex_config.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def _torch_items(path: Path) -> Iterator[tuple[str, torch.Tensor]]:
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    yield from state.items()


def thinker_lm_weights(served: Iterable[tuple[str, torch.Tensor]], ckpt: Path, cfg: dict
                       ) -> Iterator[tuple[str, torch.Tensor]]:
    """The checkpoint's Thinker LM in ``lm_name`` space, given the weights vLLM read from the served model directory
    (``served``: MiMo as released). Same selection as ``amphionlive1.model.load_thinker_weights``:

    - ``lm.pt`` present: it replaces the base entirely (``served`` is drained, not loaded);
    - else ``lora.pt`` + ``duplex_config.json``'s ``thinker_lora``: merged into the base it was trained on, which is
      ``served`` (MiMo as released) or a Stage-3 ``lm.pt`` named by ``init_from`` / ``cfg['thinker_base']``.
    """
    ckpt = Path(ckpt)
    if (ckpt / 'lm.pt').is_file():
        for _ in served:            # vLLM's iterator must be consumed; the checkpoint's full LM replaces it
            pass
        yield from merge_lora_stream(_torch_items(ckpt / 'lm.pt'), {}, 0.0)
        return
    meta = checkpoint_metadata(ckpt)
    settings = meta.get('thinker_lora')
    if not settings or not (ckpt / 'lora.pt').is_file():
        raise FileNotFoundError(f'{ckpt} has neither lm.pt nor lora.pt with thinker_lora in duplex_config.json')
    from . import ensure_serving_path
    ensure_serving_path()
    from amphionlive1.model import thinker_lora_base     # one rule for both servers (ASR-LoRA / Stage-3 / override)
    base_path = thinker_lora_base(meta, cfg)
    if base_path is None:
        base = served
    else:
        for _ in served:
            pass
        base = _torch_items(base_path)
    pairs = lora_pairs(torch.load(ckpt / 'lora.pt', map_location='cpu', weights_only=True))
    yield from merge_lora_stream(base, pairs, lora_scale(settings))


def head_weights(ckpt: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """``audio_proj.pt`` and ``heads.pt`` as wrapper parameter names (``audio_proj.fc1.weight``,
    ``fusion.window_transformer.0.qkv.weight``, ...). Buffers (``fusion.text_rms``) are included."""
    ckpt = Path(ckpt)
    for k, v in torch.load(ckpt / 'audio_proj.pt', map_location='cpu', weights_only=True).items():
        yield f'audio_proj.{k}', v
    yield from split_heads(torch.load(ckpt / 'heads.pt', map_location='cpu', weights_only=False))


def split_heads(heads: dict) -> Iterator[tuple[str, torch.Tensor]]:
    unknown = set(heads) - set(HEAD_MODULES) - set(HEAD_METADATA)
    if unknown:
        raise ValueError(f'heads.pt has unknown entries {sorted(unknown)}')
    for module in HEAD_MODULES:
        for k, v in (heads.get(module) or {}).items():
            yield f'{module}.{k}', v


def route(name: str) -> tuple[str, str]:
    """Wrapper weight name -> (component, name inside it); the component is an attribute of ``AmphionLiveThinker``."""
    head, _, rest = name.partition('.')
    if head in ('audio_proj',) + HEAD_MODULES and rest:
        return head, rest
    raise ValueError(f'not a head weight: {name}')
