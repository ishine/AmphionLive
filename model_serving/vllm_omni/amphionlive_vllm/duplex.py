"""The vLLM-Omni full-duplex plugin for AmphionLive (``/v1/realtime``). GPU host only (imports vLLM-Omni). Phase 1
skeleton modelled on ``vllm_omni/model_executor/models/nemotron_voicechat/duplex/plugin.py`` (vLLM-Omni 0.34): one
resumable Stage-0 request per session, one 80 ms microphone block per append, ``max_tokens: 1``, greedy, and the
model decides by itself when to speak and when to stop (``supports_model_native_turn_policy``; no server VAD).

Phase 1 projects the Thinker's text and yields as Realtime events. Not yet: speech (stage 1), tool calls
(``tool_call`` events, the delegation flow), inserts from ``conversation.item.create``, greetings, recordings, and
the per-session decode overrides of ``session.start`` (``decode_presets.py``).
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexOutputAction, DuplexOutputDecision
from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt
from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState, DuplexModelPlugin
# The exact-80 ms PCM buffer and its decoder are model-agnostic; reuse NemotronVoiceChat's (same frame size).
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import (NemotronVoiceChatPcmAppendBuffer,
                                                                             decode_pcm_f32le)

import numpy as np

from . import ensure_serving_path
from .append_plan import AppendState
from .slots import FRAME_SAMPLES

logger = init_logger(f'vllm.{__name__}')       # vLLM's logging config only handles the "vllm" logger tree


def capabilities(max_sessions: int) -> DuplexCapabilities:
    return DuplexCapabilities(
        supports_model_native_turn_policy=True,
        supports_external_turn_signal=False,
        supports_client_commit=False,          # the model hears the user continuously; there is no "end of turn"
        supports_barge_in=False,               # barge-in is the model's own yield, not the framework's VAD
        supports_input_append=True,
        supports_replace_latest_chunk=False,
        supports_reencode_context=False,
        supports_rollback_to_checkpoint=False,
        supports_turn_commit_only=False,
        supports_model_internal_state=True,    # fusion window, encoder caches, FrameFeedback live in the stage
        supports_stage_resumption=True,
        supports_core_resumable_request=True,
        supports_independent_io_streams=True,
        supports_realtime_endpoint=True,
        supports_multi_session=max_sessions > 1,
        supports_multi_session_same_replica=max_sessions > 1,
        supports_session_lease=True,
        session_admission_mode='engine_managed',
        requires_model_runner_kv=True,
        requires_native_stage_role=True,
        adapter_patterns=['scheduler_data_plane'],
        signal_sources=['model_native', 'client_event'],
        stage_handoff_transport='scheduler_data_plane',
        chunk_period_ms=80,
        target_barge_in_latency_ms=None,
    )


class AmphionLiveDuplexPlugin(DuplexModelPlugin):
    plugin_id = 'amphionlive1'
    #: One silence unit (startup warmup, turn continuation) is one 80 ms frame at 16 kHz: ``plan_append`` takes exactly
    #: that (``decode_pcm_f32le(exact_frame=True)``); the framework default is 16000 samples.
    silence_continuation_samples = FRAME_SAMPLES
    silence_continuation_sample_rate_hz = 16000

    def __init__(self, encode_audio) -> None:
        super().__init__(encode_audio)
        from amphionlive_vllm.data_plane import AmphionLiveDataPlane
        self.data_plane = AmphionLiveDataPlane(encode_audio)
        self._tok = None
        self._lock = asyncio.Lock()
        self._states: dict[str, AppendState] = {}   # session id -> planning state

    # ---- engine policy

    def configure_sampling_params(self, *, runtime_config, defaults):
        configured = [p.clone() if isinstance(p, SamplingParams) else p for p in defaults]
        for p in configured:
            if isinstance(p, SamplingParams):
                p.output_kind = RequestOutputKind.DELTA      # per-wake deltas, never cumulative audio
        s0 = configured[0] if configured else None
        if isinstance(s0, SamplingParams):
            s0.temperature, s0.top_p, s0.top_k, s0.max_tokens, s0.ignore_eos = 0.0, 1.0, 0, 1, True
        return tuple(configured)

    def plan_append(self, *, request_id, fence, session_config, runtime_config, seq, turn_seq, payload, final,
                    sampling_params) -> DuplexAppendPlan:
        raw = decode_pcm_f32le(payload, exact_frame=True)
        state = self._states.get(fence.session_id)
        if state is None or seq == 1:
            state = self._states[fence.session_id] = AppendState(
                pad=int(runtime_config['al_pad_id']), prompt_ids=list(runtime_config['al_prompt_token_ids']),
                max_model_len=int(runtime_config['al_max_model_len']))
        batch = state.plan(seq, np.frombuffer(raw, dtype='<f4'))
        return DuplexAppendPlan(prompt=build_duplex_append_prompt(
            request_id=request_id, fence=fence, session_config=session_config, runtime_config=runtime_config,
            seq=seq, turn_seq=turn_seq, payload=dict(payload), final=final, prompt_token_ids=batch.token_ids,
            model_fields=batch.fields()))

    def decide_output(self, *, stage_id, final_stage_id, segment_finished, segment_token_ids,
                      segment_output_metadata, output) -> DuplexOutputDecision | None:
        if stage_id != 0:
            return None
        meta = dict(segment_output_metadata)
        meta['al_text_token_ids'] = list(segment_token_ids)
        meta['duplex_direct_response'] = True
        # data_plane.AmphionLiveDataPlane projects these ids with the current server's reply framing (pad -> listen,
        # header -> nothing, reply ids -> text, end -> end_of_turn); yield / tool_call events are not mapped yet.
        return DuplexOutputDecision(action=DuplexOutputAction.DIRECT_RESPONSE, metadata=meta,
                                    final_output_type='text')

    # ---- session policy

    def create_session_state(self) -> DefaultDuplexModelSessionState:
        return DefaultDuplexModelSessionState(audio_buffer=NemotronVoiceChatPcmAppendBuffer())

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return capabilities(max_sessions)

    def validate_client_extra_body(self, extra_body) -> None:
        return None

    async def prepare_runtime_config(self, config, *, model_config):
        async with self._lock:
            if self._tok is None:
                from transformers import AutoTokenizer
                self._tok = await asyncio.to_thread(AutoTokenizer.from_pretrained, model_config.tokenizer)
        runtime = self.runtime_config_for_update(config, {})
        ensure_serving_path()
        from amphionlive1.layout import MimoSessionLayout
        layout = MimoSessionLayout(self._tok)          # TODO: the checkpoint's own frontend contract (checkpoint_contract)
        mode = runtime['mode']
        text = layout.system_text(mode, (), language=runtime['language'], instructions=runtime['instructions'])
        runtime['al_prompt_token_ids'] = layout.system_ids(text, tools=mode == 'delegation')
        runtime['al_pad_id'] = int(self._tok.pad_token_id)
        # The reply header the Thinker writes after <|im_start|> (not reply text; see reply_framing.py).
        runtime['al_header_ids'] = [int(i) for i in layout.header_ids]
        runtime['al_max_model_len'] = int(model_config.max_model_len)
        self.data_plane.configure_runtime(runtime, tokenizer=self._tok)
        return runtime

    def runtime_config_for_update(self, config, current) -> dict:
        eb = config.extra_body if isinstance(getattr(config, 'extra_body', None), dict) else {}
        out = deepcopy(dict(current))
        out.update({
            'mode': 'delegation' if eb.get('mode') == 'delegation' else 'qa',
            'language': 'zh' if eb.get('language') == 'zh' else 'en',
            'instructions': config.instructions or '',
            # the yield / pad-bias knobs batched_server takes as flags (--yield-window 3 --yield-threshold 0.25 ...)
            'yield_window': int(eb.get('yield_window', 3)),
            'yield_threshold': float(eb.get('yield_threshold', 0.25)),
            'start_pad_bias': float(eb.get('start_pad_bias', -1.5)),
        })
        return out

    def data_plane_context(self, **kwargs):
        return None
