"""Stage 0 of AmphionLive on vLLM-Omni: the Thinker, one slot per 80 ms frame. GPU only (imports vLLM); Phase 1
skeleton, written against vLLM 0.34 / vLLM-Omni 0.34 and modelled on vLLM-Omni's
``nemotron_voicechat_thinker.py`` (the closest existing model: cache-aware FastConformer + per-frame channel fusion
in front of a hybrid backbone on vLLM, one resumable request per duplex session).

What vLLM does: MiMo's 32 layers (8 full attention on paged KV, 24 gated-delta layers on vLLM's mamba state cache),
the final norm and ``lm_head``, continuous batching of all sessions, CUDA graphs for the decode step.

What this class adds, per request (= per session), in ``preprocess`` (inputs) and ``postprocess`` (outputs):

- the slot input of ``BatchedThinker._step_body``: the text / yield embedding, ``audio_proj`` of the user frame,
  ``UserChannelFusion`` over the session's 37-frame window (model-owned state: ``zhist``), handed to vLLM as
  ``inputs_embeds``;
- the user channel: a ``LiveUserEncoder`` per session over the stage's Nemotron encoder, fed by the append's PCM
  (or precomputed frames for a teacher-forced replay);
- the per-slot pad bias (``compute_logits``), and after the step the runner-up, the pad margin and the yield
  probability (``control_head`` plus the V4 audio yield head), returned as multimodal outputs; ``FrameFeedback``
  decides the next live frame's input from them.

Not yet (see docs/models/amphionlive1/vllm-omni-port.md): batching the fusion / encoder across requests
(``preprocess_batch``), the talker hand-off (hidden states to stage 1), interleaved (fusion-free) checkpoints,
shared-prompt snapshots, tool-call and header writing between frames, every ``TODO(gpu)`` below.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix

from . import ensure_serving_path
from .slots import ENCODER_DIM, FrameFeedback, SlotBatch
from .weights import HEAD_MODULES, head_weights, route, thinker_lm_weights

ensure_serving_path()
from amphionlive1 import model as dx  # noqa: E402
from amphionlive1.yield_head import (CausalAudioYieldHead, audio_yield_is_banded, default_yield_readout,  # noqa: E402
                                     readout_yield_logits, validate_audio_yield_checkpoint)

# Under "vllm.": vLLM's logging config only gives the "vllm" logger a handler, so a plain __name__ logger in the worker
# is silent (on 11-28 the "thinker loaded" line below never showed).
logger = init_logger(f'vllm.{__name__}')

_LM_ARCH = 'Qwen3_5ForCausalLM'
_LM_CLASS = 'vllm.model_executor.models.qwen3_5'


def _lm_class():
    from importlib import import_module
    return import_module(_LM_CLASS).Qwen3_5ForCausalLM


def _request_id(info: dict) -> str:
    rid = info.get('request_id') or info.get('req_id')
    if not isinstance(rid, str):
        raise ValueError('AmphionLive thinker: runner did not pass the request id')
    return rid


class AmphionLiveThinker(nn.Module, HasInnerState, IsHybrid):
    omni_client_multimodal_output_keys = ('al_token', 'al_alt', 'al_margin', 'al_yield_prob', 'al_fired')

    # The backbone's hybrid cache is MiMo's: delegate the state geometry to vLLM's own Qwen3.5 class (it reads
    # ``model_config.hf_text_config``, MiMo's text_config).
    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return _lm_class().get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return _lm_class().get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return _lm_class().get_mamba_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = '') -> None:
        super().__init__()
        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        section = getattr(config, 'amphionlive', None)
        if not isinstance(section, dict):
            raise ValueError('thinker/config.json has no "amphionlive" section; build the model dir with '
                             'python -m amphionlive_vllm.package')
        self.section = dict(section)
        text_cfg = config.get_text_config()
        self.hidden = int(text_cfg.hidden_size)
        self.language_model = init_vllm_registered_model(
            vllm_config=vllm_config, hf_config=text_cfg, prefix=maybe_prefix(prefix, 'language_model'),
            architectures=[_LM_ARCH])

        ckpt = Path(self.section['checkpoint'])
        heads = torch.load(ckpt / 'heads.pt', map_location='cpu', weights_only=False)
        if heads.get('interleave_config') is not None:
            raise NotImplementedError('interleaved (fusion-free) checkpoints: Phase 2 (amphionlive1/interleave.py)')
        yield_cfg = heads.get('yield_audio_config')
        fusion_window = (dx.checkpoint_fusion_window(heads) if yield_cfg is not None
                         else int(self.section.get('fusion_window_frames', 38)))
        self.audio_proj = dx.AudioProjector(ENCODER_DIM, self.hidden)
        self.fusion = dx.UserChannelFusion(self.hidden, dim=int(self.section.get('fusion_dim', 1024)),
                                           window_frames=fusion_window,
                                           open_user_norm=dx.checkpoint_open_user_norm(heads))
        self.control_embedding = nn.Embedding(dx.CONTROL_SLOTS, self.hidden)
        self.control_head = nn.Linear(self.hidden, dx.CONTROL_SLOTS)
        self.audio_yield_head = None
        if yield_cfg is not None:
            options = dict(yield_cfg)
            options.pop('audio_dim', None)
            self.audio_yield_head = CausalAudioYieldHead(
                self.hidden, ENCODER_DIM, window_layer=dx._WindowLayer if audio_yield_is_banded(heads) else None,
                **options)
        validate_audio_yield_checkpoint(self, heads)
        self.yield_readout = default_yield_readout(self)
        self.hist_len = self.fusion.window_frames - 1

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer)
        self.pad_id = int(tok.pad_token_id)
        self.im_start = int(tok.convert_tokens_to_ids('<|im_start|>'))
        self.im_end = int(tok.convert_tokens_to_ids('<|im_end|>'))

        # vLLM-Omni AR runner contract (as NemotronVoiceChat): we replace every position's embedding and read every
        # step's hidden state.
        self.have_multimodal_outputs = True
        # forward returns the backbone's hidden-state tensor and the multimodal outputs come from postprocess after it
        # (as BreezeTTS / the Qwen3-Omni talker declare). Without this the Omni runner treats the forward as structured
        # output and drops FULL CUDA graphs; with no compiled submodule there is no PIECEWISE either, so on 11-28 the
        # backbone ran eager ("Skipping encoder and decoder CUDA graph capture").
        self.mrv2_forward_returns_tensor = True
        self.has_preprocess = True
        self.has_postprocess = True
        self.requires_full_prefix_cached_hidden_states = False
        self.gpu_resident_buffer_keys: set = set()

        self._sessions: dict[str, dict[str, Any]] = {}
        # Pad biases of the rows this forward samples, in preprocess order. TODO(gpu): confirm the runner samples rows
        # in the order it calls preprocess; otherwise move the bias into the MRv2 custom sampler (as NemotronVoiceChat).
        self._row_bias: list[float] = []
        self.__dict__['_encoder'] = None          # outside the module tree: vLLM checks every parameter was loaded

    # ------------------------------------------------------------------ vLLM model protocol

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        # Placeholder; preprocess supplies every position's embedding.
        dtype = self.vllm_config.model_config.dtype
        return torch.zeros(input_ids.shape[0], self.hidden, device=input_ids.device, dtype=dtype)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **_: Any):
        # TODO(gpu): Qwen3.5's rotary is MRoPE (mrope_section [11, 11, 10]); text positions are equal on all three
        # axes, so 1-D positions must give BatchedThinker's RoPE. Check one step's hidden state against it.
        return self.language_model(input_ids=None, positions=positions, intermediate_tensors=intermediate_tensors,
                                   inputs_embeds=inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor, sampling_metadata: Any = None) -> torch.Tensor:
        logits = self.language_model.compute_logits(hidden_states)
        bias, self._row_bias = self._row_bias, []
        if logits is not None and bias and len(bias) == logits.shape[0]:
            logits[:, self.pad_id] += torch.tensor(bias, device=logits.device, dtype=logits.dtype)
        elif bias:
            logger.warning('amphionlive thinker: %d biases for %d sampled rows; bias skipped',
                           len(bias), 0 if logits is None else logits.shape[0])
        return logits

    # ------------------------------------------------------------------ sessions

    def _session(self, rid: str, runtime: dict, device) -> dict:
        s = self._sessions.get(rid)
        if s is not None:
            return s
        from amphionlive1.live_encoder import LiveUserEncoder
        s = {
            'seq': None, 'append_start': 0, 'batch': None,
            'zhist': None,                         # [37, dim] once the first slots ran
            'frames': [], 'next_frame': 0,         # encoder frames of this session, the next one to read
            'encoder': LiveUserEncoder(self._encoder, user_lag=dx.USER_FRAME_LAG, device=device,
                                       cuda_graph=False) if self._encoder is not None else None,
            'feedback': FrameFeedback(pad=self.pad_id, im_start=self.im_start, im_end=self.im_end,
                                      yield_window=int(runtime.get('yield_window', 3)),
                                      yield_threshold=float(runtime.get('yield_threshold', 0.25)),
                                      pad_bias=float(runtime.get('start_pad_bias', 0.0))),
            'audio_history': None, 'last': None,
        }
        self._sessions[rid] = s
        return s

    def _take_frames(self, s: dict, batch: SlotBatch, device) -> None:
        if batch.user_frames is not None:
            s['frames'].extend(torch.from_numpy(batch.user_frames).to(device).unbind(0))
        elif batch.pcm is not None:
            enc = s['encoder']
            if enc is None:
                raise RuntimeError('PCM append but the encoder is not loaded')
            enc.push(torch.from_numpy(batch.pcm))
            s['frames'] = enc.frames             # LiveUserEncoder keeps the session's frames in order

    # ------------------------------------------------------------------ per step

    @torch.inference_mode()
    def preprocess(self, input_ids: torch.Tensor, input_embeds, **info: Any):
        rid = _request_id(info)
        duplex = info.get('duplex') if isinstance(info.get('duplex'), dict) else None
        if duplex is None:
            raise NotImplementedError('AmphionLive thinker serves duplex sessions only (session_mode: duplex)')
        device = input_ids.device
        runtime = duplex.get('runtime_config') or {}
        s = self._session(rid, runtime, device)
        computed = int(info.get('_omni_num_computed_tokens', 0) or 0)
        fields = {k: v for k, v in duplex.items() if k.startswith('al_')}
        if s['seq'] != fields.get('al_seq'):
            batch = SlotBatch.from_fields(fields)
            s.update(seq=batch.seq, append_start=computed, batch=batch)
            self._take_frames(s, batch, device)
        batch: SlotBatch = s['batch']
        offset, span = computed - s['append_start'], int(input_ids.shape[0])
        if offset < 0 or offset + span > len(batch.slots):
            raise ValueError(f'AmphionLive thinker: positions [{offset}, {offset + span}) outside the append '
                             f'({len(batch.slots)} slots)')
        slots = list(batch.slots[offset:offset + span])
        users, closed, yields, ids = [], [], [], []
        for i, slot in enumerate(slots):
            if slot.auto:
                slot = slots[i] = s['feedback'].next_slot()
            if slot.user:
                if s['next_frame'] >= len(s['frames']):
                    raise RuntimeError('frame slot scheduled before its encoder frame (EncoderClock out of step)')
                users.append(s['frames'][s['next_frame']])
                s['next_frame'] += 1
            ids.append(slot.token)
            closed.append(slot.closed)
            yields.append(slot.yield_in)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            e = self.language_model.embed_input_ids(torch.tensor(ids, device=device))
            ymask = torch.tensor(yields, device=device)[:, None]
            e = torch.where(ymask, self.control_embedding.weight[dx.YIELD_SLOT].to(e.dtype)[None], e)
            u = torch.zeros_like(e)
            umask = torch.tensor([sl.user for sl in slots], device=device)
            if users:
                raw = torch.stack([f.to(device, torch.float32).reshape(-1) for f in users])
                u[umask] = self.audio_proj(raw.to(self.audio_proj.fc1.weight.dtype)).to(e.dtype)
            cmask = torch.tensor(closed, device=device)
            history = None if s['zhist'] is None else s['zhist'][None]
            fused, z = self.fusion(e[None], u[None], cmask[None], history=history)
            hist = z[0] if history is None else torch.cat([s['zhist'], z[0]], dim=0)
            if s['zhist'] is None:
                s['zhist'] = torch.zeros(self.hist_len, z.shape[-1], dtype=z.dtype, device=device)
            hist = hist[-self.hist_len:]
            s['zhist'][self.hist_len - hist.shape[0]:].copy_(hist)   # right-aligned, as BatchedThinker.prefill
        last = slots[-1]
        if offset + span == len(batch.slots):          # this forward samples the append's output
            self._row_bias.append(last.bias)
            s['last'] = {'slot': last, 'user': users[-1] if last.user else None}
        return input_ids, fused[0].to(self.vllm_config.model_config.dtype), {}

    @torch.inference_mode()
    def postprocess(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        rid = kwargs.get('request_id') or kwargs.get('req_id')
        s = self._sessions.get(rid) if isinstance(rid, str) else None
        if s is None or s.get('last') is None or hidden_states is None or not hidden_states.numel():
            return {}
        last, s['last'] = s['last'], None
        slot = last['slot']
        h = hidden_states[-1]
        logits = self.language_model.compute_logits(h[None])[0].float()
        logits[self.pad_id] += slot.bias
        token = int(logits.argmax())
        others = logits.clone()
        others[self.pad_id] = float('-inf')
        alt = int(others.argmax())
        margin = float(logits[self.pad_id] - others[alt])
        if self.audio_yield_head is not None and last['user'] is not None:
            text = torch.tensor([[not slot.closed]], device=h.device)
            ylog, s['audio_history'], _, _ = readout_yield_logits(
                self, h[None, None], last['user'].to(h.device, torch.float32).reshape(1, 1, -1),
                audio_history=s['audio_history'], text=text, readout=self.yield_readout)
            yprob = float(ylog.reshape(-1)[0].sigmoid())
        else:
            yprob = float(self.control_head(h.to(self.control_head.weight.dtype))[dx.YIELD_SLOT].sigmoid())
        fired = s['feedback'].observe(token, yprob) if slot.user else False
        # TODO(Phase 2): {'al_hidden': h} to stage 1 for the bridge (ThinkerTalkerBridge.condition).
        return {'al_token': token, 'al_alt': alt, 'al_margin': margin, 'al_yield_prob': yprob, 'al_fired': fired}

    def on_requests_finished(self, finished_req_ids) -> None:
        for rid in finished_req_ids:
            self._sessions.pop(str(rid), None)

    # ------------------------------------------------------------------ weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """``weights``: what vLLM read from thinker/ (MiMo as released). The LM comes from the checkpoint (``lm.pt``,
        or the base with ``lora.pt`` merged), the heads from ``audio_proj.pt`` / ``heads.pt``, the encoder from
        its ``.nemo``."""
        ckpt = Path(self.section['checkpoint'])
        cfg = {'mimo_path': self.section.get('mimo_path', self.vllm_config.model_config.model),
               'thinker_base': self.section.get('thinker_base')}
        loaded = {f'language_model.{n}' for n in
                  self.language_model.load_weights(thinker_lm_weights(weights, ckpt, cfg))}
        states: dict[str, dict[str, torch.Tensor]] = {}
        for name, tensor in head_weights(ckpt):
            component, local = route(name)
            states.setdefault(component, {})[local] = tensor
        device = self.vllm_config.device_config.device
        for component in ('audio_proj',) + HEAD_MODULES:
            module = getattr(self, component, None)
            if module is None:
                continue
            module.load_state_dict(states.get(component, {}), strict=True)
            module.to(device)
            loaded |= {f'{component}.{n}' for n, _ in module.named_parameters()}
        self.audio_proj.float()                   # as load_model: the projector runs in fp32
        # vLLM loads the model with the torch default dtype set to the model's (bf16); the encoder runs in fp32 as in
        # load_model, so build it under fp32 (otherwise NeMo's conv weights come out bf16 and the fp32 features fail).
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            encoder = dx.NemotronStreamingEncoder(self.section['encoder_path'], self.section['att_context_size'])
        finally:
            torch.set_default_dtype(default_dtype)
        encoder.to(device=device, dtype=torch.float32).eval()
        from amphionlive1.live_encoder import build_silence_prime
        encoder.silence_prime = build_silence_prime(encoder, int(self.section.get('encoder_prime_frames', 76)))
        self.__dict__['_encoder'] = encoder
        logger.info('AmphionLive thinker loaded: %d LM tensors, heads %s, encoder %s', len(loaded),
                    sorted(states), self.section['encoder_path'])
        self._log_compile_state()
        return loaded

    def _log_compile_state(self) -> None:
        """Which @support_torch_compile modules are active: PIECEWISE graphs need one (11-28: none was, cause open)."""
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
        wrapped = [(name or '<root>', bool(getattr(m, 'do_not_compile', True))) for name, m in self.named_modules()
                   if isinstance(m, TorchCompileWithNoGuardsWrapper)]
        cc = self.vllm_config.compilation_config
        logger.info('AmphionLive thinker compile: mode %s, cudagraph_mode %s, compiled modules %s, not compiled %s',
                    getattr(cc, 'mode', None), getattr(cc, 'cudagraph_mode', None),
                    [n for n, off in wrapped if not off], [n for n, off in wrapped if off])
