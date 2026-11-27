"""Which slots each duplex append schedules (pure; the plugin's ``plan_append`` wraps it). CPU-testable.

A session is one resumable Stage-0 request. Append ``seq`` (1, 2, ...) carries one 80 ms microphone block, and:

- ``seq == 1``: the system prompt (and anything prefilled before the first frame) followed by the first live frame;
- later: one live frame, preceded by any text inserted since the last append (typed text, agent notices), which the
  current engine also prefills before that session's next frame.

One live frame per append is always schedulable: after ``seq`` blocks the encoder has at least ``seq`` frames ready
(``EncoderClock``; frames come in pairs every 160 ms), which ``plan`` asserts. The second frame of a pair waits up
to one block for the next append (``frame_wait_ms``), the price of ``max_tokens: 1`` per append.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .slots import FRAME_SAMPLES, EncoderClock, SlotBatch, live_frame_slot, prompt_slots


@dataclass
class AppendState:
    pad: int
    prompt_ids: list[int]
    max_model_len: int
    clock: EncoderClock = field(default_factory=EncoderClock)
    samples: int = 0               # microphone samples appended so far
    frames: int = 0                # frame slots scheduled so far
    positions: int = 0             # Stage-0 positions scheduled so far
    inserts: list[list[int]] = field(default_factory=list)

    def insert(self, ids: list[int]) -> None:
        if not ids:
            raise ValueError('empty insert')
        self.inserts.append([int(i) for i in ids])

    def plan(self, seq: int, pcm: np.ndarray) -> SlotBatch:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if pcm.size != FRAME_SAMPLES:
            raise ValueError(f'one append is one 80 ms block ({FRAME_SAMPLES} samples), got {pcm.size}')
        if seq != self.frames + 1:
            raise ValueError(f'append seq {seq} after {self.frames} frames: appends must be planned in order')
        slots = prompt_slots(self.prompt_ids) if seq == 1 else []
        for ids in self.inserts:
            slots += prompt_slots(ids)
        slots.append(live_frame_slot(self.pad))
        if self.positions + len(slots) + 1 > self.max_model_len:
            raise ValueError(f'session reached the Stage-0 max_model_len ({self.max_model_len} positions); '
                             'start a new session (the current server closes it the same way)')
        ready = self.clock.frames_ready(self.samples + pcm.size)
        if ready < self.frames + 1:
            raise AssertionError(f'frame {self.frames} scheduled but only {ready} encoder frames ready')
        self.inserts = []
        self.samples += pcm.size
        self.frames += 1
        self.positions += len(slots)
        return SlotBatch(slots, seq, pcm=pcm)

    def frame_wait_ms(self) -> float:
        """How long the frame just scheduled had been ready before its append (0 or 80 ms)."""
        prev = self.clock.frames_ready(self.samples - FRAME_SAMPLES)
        return 80.0 if prev >= self.frames else 0.0
