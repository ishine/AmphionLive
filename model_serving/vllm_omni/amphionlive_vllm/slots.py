"""The slot contract between the duplex plugin (plans appends) and the Thinker stage (``AmphionLiveThinker``). Pure.

Every Thinker position is one *slot*, as in ``BatchedThinker``: its input is a token id, whether the yield embedding
replaces it, whether it reads a user-audio frame, whether the slot is *closed* (the carrier is the user embedding, not
the text), and the pad-logit bias applied when that slot's output is sampled. The kinds:

====================  ==========================  ======  ========  ======  ===========================================
kind                  token                       yield   user      closed  where today
====================  ==========================  ======  ========  ======  ===========================================
prompt / insert       text ids                    no      no        no      ``BatchedThinker.prefill`` (``_prefill_ids``)
frame (80 ms)         previous output             maybe   yes       maybe   ``BatchedSession.frame_input`` + ``step``
tool / header         previous output (or forced) no      no        no      ``BatchedSession.tool_input`` + ``step``
====================  ==========================  ======  ========  ======  ===========================================

One duplex append is one engine wake of the session's resumable Stage-0 request; it schedules ``len(slots)`` positions
and samples after the last one (``max_tokens: 1``). The first append of a session carries the system prompt and its
first frame. ``SlotBatch.fields()`` is what goes into ``build_duplex_append_prompt(model_fields=...)``; the worker
reads it back with ``SlotBatch.from_fields``.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

FRAME_SAMPLES = 1280          # 80 ms at 16 kHz
ENCODER_DIM = 1024

FIELD_KEYS = ('al_tokens', 'al_yield', 'al_user', 'al_closed', 'al_bias', 'al_auto', 'al_seq', 'al_pcm',
              'al_user_frames')


@dataclass
class Slot:
    token: int
    yield_in: bool = False
    user: bool = False             # reads the session's next encoder frame (frame slots only)
    closed: bool = False
    bias: float = 0.0              # added to the pad logit of this slot's output (only the last slot is sampled)
    auto: bool = False             # a live frame: token / yield / closed / bias come from the stage's FrameFeedback

    def __post_init__(self):
        if isinstance(self.token, bool) or int(self.token) != self.token or self.token < 0:
            raise ValueError(f'slot token must be a non-negative int, got {self.token!r}')
        if self.closed and not self.user:
            raise ValueError('a closed slot carries the user embedding, so it must read a user frame')
        if self.yield_in and not self.user:
            raise ValueError('the yield embedding is read on an audio frame (BatchedSession.frame_input)')
        if self.auto and not self.user:
            raise ValueError('an auto slot is a live audio frame')


def prompt_slots(ids: list[int]) -> list[Slot]:
    """Text slots: the system prompt, a typed-text or agent-notice insert (open, no user audio)."""
    return [Slot(int(i)) for i in ids]


def tool_slot(token: int, *, word_step: bool = False) -> Slot:
    """One tool-call / header token written between frames; ``word_step`` forbids pad (``bias=-inf``) as today."""
    return Slot(int(token), bias=float('-inf') if word_step else 0.0)


def frame_slot(token: int, *, yield_in: bool, closed: bool, bias: float = 0.0) -> Slot:
    """An audio frame with explicit inputs (teacher-forced replay of a ``BatchedThinker`` trace)."""
    return Slot(int(token), yield_in=bool(yield_in), user=True, closed=bool(closed), bias=float(bias))


def live_frame_slot(placeholder: int) -> Slot:
    """A live audio frame. Its input depends on the previous frame's output, which the plugin may not have seen yet
    when it plans this append (the frame's audio arrives before the previous step's result is projected), so the
    stage fills it in from its own ``FrameFeedback`` (as NemotronVoiceChat keeps its previous text token worker-side).
    ``placeholder`` (the pad id) is only what the scheduler records."""
    return Slot(int(placeholder), user=True, auto=True)


def encode_f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()


def decode_f32(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s, validate=True), dtype='<f4').copy()


@dataclass
class SlotBatch:
    """The slots of one append plus its audio: ``pcm`` (16 kHz f32, a multiple of 1280 samples, encoded in the stage)
    or, for teacher-forced replay against ``BatchedThinker``, precomputed ``user_frames`` [n, 1024]."""
    slots: list[Slot]
    seq: int                                   # the session's append counter (the framework's per-epoch seq)
    pcm: Optional[np.ndarray] = None
    user_frames: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.slots:
            raise ValueError('an append schedules at least one slot')
        if self.seq < 1:
            raise ValueError('append seq starts at 1')
        if self.pcm is not None and self.user_frames is not None:
            raise ValueError('pass pcm or user_frames, not both')
        n_user = sum(s.user for s in self.slots)
        if self.user_frames is not None:
            frames = np.asarray(self.user_frames, dtype=np.float32)
            if frames.ndim != 2 or frames.shape != (n_user, ENCODER_DIM):
                raise ValueError(f'user_frames must be [{n_user}, {ENCODER_DIM}], got {frames.shape}')
            self.user_frames = frames
        if self.pcm is not None:
            pcm = np.asarray(self.pcm, dtype=np.float32).reshape(-1)
            if pcm.size % FRAME_SAMPLES:
                raise ValueError(f'pcm must be whole 80 ms frames ({FRAME_SAMPLES} samples), got {pcm.size}')
            self.pcm = pcm
        if n_user and self.pcm is None and self.user_frames is None:
            raise ValueError(f'{n_user} slot(s) read user audio but the append carries none')

    @property
    def token_ids(self) -> list[int]:
        """The append's ``prompt_token_ids``: the scheduler sees real ids; the stage replaces their embeddings."""
        return [s.token for s in self.slots]

    @property
    def sampled_bias(self) -> float:
        return self.slots[-1].bias

    def fields(self) -> dict:
        out = {
            'al_seq': int(self.seq),
            'al_tokens': self.token_ids,
            'al_yield': [s.yield_in for s in self.slots],
            'al_user': [s.user for s in self.slots],
            'al_closed': [s.closed for s in self.slots],
            'al_bias': [s.bias for s in self.slots],
            'al_auto': [s.auto for s in self.slots],
        }
        if self.pcm is not None:
            out['al_pcm'] = encode_f32(self.pcm)
        if self.user_frames is not None:
            out['al_user_frames'] = encode_f32(self.user_frames)
        out.update(self.meta)
        return out

    @classmethod
    def from_fields(cls, f: dict) -> 'SlotBatch':
        n = len(f['al_tokens'])
        auto = f.get('al_auto', [False] * n)
        if any(len(x) != n for x in (f['al_yield'], f['al_user'], f['al_closed'], f['al_bias'], auto)):
            raise ValueError('slot field lengths differ')
        slots = [Slot(int(t), yield_in=bool(y), user=bool(u), closed=bool(c), bias=float(b), auto=bool(a))
                 for t, y, u, c, b, a in zip(f['al_tokens'], f['al_yield'], f['al_user'], f['al_closed'], f['al_bias'],
                                             auto)]
        frames = f.get('al_user_frames')
        pcm = f.get('al_pcm')
        meta = {k: v for k, v in f.items() if k not in FIELD_KEYS}
        return cls(slots, int(f['al_seq']), pcm=decode_f32(pcm) if pcm is not None else None,
                   user_frames=decode_f32(frames).reshape(-1, ENCODER_DIM) if frames is not None else None, meta=meta)


class FrameFeedback:
    """The listening part of ``BatchedSession.frame_input`` / ``frame_output``, kept by the Thinker stage per request
    (``live_frame_slot``): which token, yield flag and closed flag the next frame reads, given what this frame wrote.
    Same rules, same order:

    - an ``<|im_start|>`` input opens the reply; ``<|im_end|>`` input or a consumed yield closes it after this slot;
    - a slot is closed unless a reply is open or a yield is being consumed, and a pad input is closed too;
    - after a yield the next input is the yield embedding (``consumed``) on a pad token.

    Not here yet (Phase 2 moves the whole ``BatchedSession`` next to the stage instead of re-writing it): header
    tails, forced replies, tool calls, the speech-confirmed yield (``min_user_speech_frames``), native listening.
    """

    def __init__(self, *, pad: int, im_start: int, im_end: int, yield_window: int = 3,
                 yield_threshold: float = 0.25, pad_bias: float = 0.0):
        self.pad, self.im_start, self.im_end = int(pad), int(im_start), int(im_end)
        self.prev, self.consumed, self.is_open = self.pad, False, False
        self.pad_bias = float(pad_bias)
        # advance_yield state (amphionlive1.deferred_listening), speech confirmation off
        self.yield_window, self.yield_threshold = int(yield_window), float(yield_threshold)
        self.min_user_speech_frames = 0
        self.recent: list[float] = []
        self.speaking = False

    def next_slot(self) -> Slot:
        token_in, consumed = self.prev, self.consumed
        if token_in == self.im_start:
            self.is_open = True
        closed = not (self.is_open or consumed) or (token_in == self.pad and not consumed)
        if token_in == self.im_end or consumed:
            self.is_open = False
        bias = self.pad_bias if not self.is_open else 0.0
        return frame_slot(token_in, yield_in=consumed, closed=closed, bias=bias)

    def observe(self, token: int, yield_prob: float) -> bool:
        """This frame's output. Returns whether the model yielded (the plugin then emits ``yield`` and stops the talk)."""
        from . import ensure_serving_path
        ensure_serving_path()
        from amphionlive1.deferred_listening import advance_yield
        consumed = self.consumed
        if token == self.im_start:
            self.speaking = True
        fires, _ = advance_yield(self, yield_prob, speaking=self.speaking, consumed=consumed)
        if consumed:
            token = self.pad
        if token == self.im_end:
            self.speaking = False
        if fires:
            self.speaking = False
        self.prev = self.pad if fires else int(token)
        self.consumed = fires
        return fires


class EncoderClock:
    """How many user frames the cache-aware Nemotron encoder has ready after ``n`` microphone samples, the rule
    ``amphionlive1.live_encoder.LiveUserEncoder.push`` follows: frames come in chunks of two (``att_context_size``
    [56, 1]); encoder frame ``k`` (``k`` odd) is ready once padded sample ``1280 k + 256`` has arrived, the padding being
    ``user_lag`` silent blocks in front (an even silence prime does not move this). The plugin uses it to know, without
    running the encoder, which appends carry a frame the stage can read (one frame slot per append: the second frame
    of a chunk waits for the next append, see the port document, "frame pairs").

    The constants are checked against ``LiveUserEncoder`` on the GPU (test plan step 2)."""

    def __init__(self, *, user_lag: int = 1, frames_per_chunk: int = 2, lookahead_samples: int = 256):
        if frames_per_chunk < 1 or user_lag < 0:
            raise ValueError('frames_per_chunk >= 1, user_lag >= 0')
        self.lag_samples = int(user_lag) * FRAME_SAMPLES
        self.per_chunk = int(frames_per_chunk)
        self.lookahead = int(lookahead_samples)

    def frames_ready(self, samples: int) -> int:
        padded = self.lag_samples + int(samples)
        # chunk c holds frames per_chunk*c .. per_chunk*(c+1)-1; ready at FRAME_SAMPLES*(last frame) + lookahead
        first_ready = FRAME_SAMPLES * (self.per_chunk - 1) + self.lookahead
        if padded < first_ready:
            return 0
        return self.per_chunk * ((padded - first_ready) // (FRAME_SAMPLES * self.per_chunk) + 1)
