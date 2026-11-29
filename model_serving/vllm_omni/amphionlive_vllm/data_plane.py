"""Output projection for amphionlive1's frame-locked thinker channel (Phase 1: text only).

The thinker emits one token per 80 ms frame. ``decide_output`` copies the segment's token ids into
``al_text_token_ids``; this data plane turns the newest one into the duplex runtime's internal events with the current
server's reply framing (``reply_framing.ReplyFraming``): pad -> listen, the assistant header after ``<|im_start|>`` ->
nothing, the reply's own ids -> text deltas of their joint decode, end-of-turn token -> end_of_turn. Audio (the
dots.tts talker) joins in Phase 2, the same way NemotronVoiceChat's Stage-2 audio does.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.plugin import DuplexDataPlane, EncodeAudio
from vllm_omni.outputs.duplex import get_duplex_output_decision

from .reply_framing import END, LISTEN, ReplyFraming


@dataclass(slots=True)
class _RequestState:
    frames: int = 0
    terminal: bool = False
    framing: ReplyFraming | None = None


def _ints(value: object) -> list[int]:
    if value is None:
        return []
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, int):
        return [value]
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        try:
            out.append(int(item.item() if hasattr(item, 'item') else item))
        except (TypeError, ValueError):
            continue
    return out


def _unwrap(output: object) -> tuple[object, object | None]:
    inner = getattr(output, 'request_output', None)
    if inner is not None and inner is not output:
        output = inner
    outputs = getattr(output, 'outputs', None)
    return output, (outputs[0] if isinstance(outputs, list) and outputs else None)


def _metadata(outer: object, output: object, completion: object | None) -> dict[str, object]:
    for source in (outer, output):
        decision = get_duplex_output_decision(source)
        if isinstance(getattr(decision, 'metadata', None), Mapping):
            return dict(decision.metadata)
    for candidate in (getattr(output, 'multimodal_output', None), getattr(completion, 'multimodal_output', None)):
        if isinstance(candidate, Mapping):
            return dict(candidate)
    return {}


class AmphionLiveDataPlane(DuplexDataPlane):
    """Engine-scoped: one per loaded plugin; ``configure_runtime`` runs at every session open."""

    def __init__(self, encode_audio: EncodeAudio) -> None:
        self._encode_audio = encode_audio
        self._requests: dict[str, _RequestState] = {}
        self._tokenizer: Any | None = None
        self._pad_id: int | None = None
        self._end_ids: frozenset[int] = frozenset()
        self._header_ids: tuple[int, ...] = ()

    def configure_runtime(self, runtime_config: Mapping[str, object], *, tokenizer: Any) -> None:
        try:
            pad_id = int(runtime_config['al_pad_id'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('amphionlive1 data plane requires al_pad_id') from exc
        try:
            header_ids = tuple(int(i) for i in runtime_config['al_header_ids'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('amphionlive1 data plane requires al_header_ids (layout.header_ids)') from exc
        im_start = (tokenizer.convert_tokens_to_ids('<|im_start|>')
                    if hasattr(tokenizer, 'convert_tokens_to_ids') else None)
        if not header_ids or (isinstance(im_start, int) and header_ids[0] != im_start):
            raise ValueError(f'al_header_ids must start with <|im_start|> ({im_start}), got {header_ids}')
        end_ids = frozenset(i for i in (getattr(tokenizer, 'eos_token_id', None),
                                        tokenizer.convert_tokens_to_ids('<|im_end|>')
                                        if hasattr(tokenizer, 'convert_tokens_to_ids') else None)
                            if isinstance(i, int) and i >= 0 and i != getattr(tokenizer, 'unk_token_id', None))
        contract = (pad_id, end_ids, header_ids)
        if self._pad_id is not None and (self._pad_id, self._end_ids, self._header_ids) != contract:
            raise ValueError('amphionlive1 data plane is engine-scoped: a later session resolved a different token contract')
        self._pad_id, self._end_ids, self._header_ids, self._tokenizer = pad_id, end_ids, header_ids, tokenizer

    def _framing(self, state: _RequestState) -> ReplyFraming:
        if state.framing is None:
            tok = self._tokenizer
            state.framing = ReplyFraming(pad=self._pad_id, end_ids=self._end_ids, header_ids=self._header_ids,
                                         decode=lambda ids: str(tok.decode(ids, skip_special_tokens=True)))
        return state.framing

    # ---- request / session bookkeeping

    def begin_request(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestState()).terminal = False

    def is_terminal(self, request_id: str | None) -> bool:
        state = self._requests.get(request_id) if request_id else None
        return bool(state and state.terminal)

    def mark_terminal(self, request_id: str) -> None:
        self._requests.setdefault(request_id, _RequestState()).terminal = True

    def close_stream(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        if active_request_id:
            self._requests.pop(active_request_id, None)
        for request_id in tuple(self._requests):
            if duplex_resource_request_belongs_to_session(request_id, session_id):
                self._requests.pop(request_id, None)

    # ---- projection

    def project(self, result: object, *, context: object | None = None) -> Iterator[dict[str, object]]:
        if not isinstance(result, dict) or not isinstance(result.get('data_plane_outputs'), list):
            return
        for output in result['data_plane_outputs']:
            yield from self.project_output(output, context=context)

    def project_output(self, output: object, *, context: object | None = None) -> Iterator[dict[str, object]]:
        if self._pad_id is None or self._tokenizer is None:
            raise RuntimeError('amphionlive1 data plane was used before runtime configuration')
        outer = output
        output, completion = _unwrap(output)
        request_id = str(getattr(output, 'request_id', None) or getattr(outer, 'request_id', None) or '')
        state = self._requests.setdefault(request_id, _RequestState())
        meta = _metadata(outer, output, completion)
        ids = _ints(meta.get('al_text_token_ids'))
        if not ids and completion is not None:
            ids = _ints(getattr(completion, 'token_ids', None))
        modalities = {m.lower() for m in (getattr(context, 'modalities', None) or ('text', 'audio'))}
        framing = self._framing(state)
        for token_id in ids[-1:]:                      # frame-locked: the newest token is this frame's
            state.frames += 1
            for kind, text in framing.feed(token_id):
                if kind == LISTEN:
                    yield {'stage_role': 'llm', 'is_listen': True, 'model_listen': True,
                           'listen_source': 'model_listen', 'data_plane_request_id': request_id, 'end_of_turn': False}
                elif kind == END:
                    yield {'stage_role': 'llm', 'is_listen': False, 'data_plane_request_id': request_id,
                           'text': '', 'end_of_turn': True}
                elif 'text' in modalities:
                    yield {'stage_role': 'llm', 'is_listen': False, 'data_plane_request_id': request_id,
                           'text': text, 'end_of_turn': False}


__all__ = ['AmphionLiveDataPlane']
