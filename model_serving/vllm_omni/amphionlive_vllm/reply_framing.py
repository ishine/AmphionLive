"""Which Thinker tokens are reply text: the reply framing of ``BatchedSession.frame_output``, per request (pure).

Every reply the Thinker writes starts with the chat template's assistant header (``layout.header_ids``:
``<|im_start|>assistant\\n<think></think>`` for MiMo). The header is not in the system prompt: the model writes it
itself before each reply, as in training, so no prompt-template change removes it. The current server never shows it
either: it reads the token stream (``<|im_start|>`` opens the header, ``header_ids[-1]`` ends it and opens the reply,
``<|im_end|>`` ends the reply) and ``reply.text`` carries only the reply's own ids, decoded together
(``mimo_decode(reply['ids'])``) and held back while the decode ends in an incomplete character. This class applies the
same rules to the frame-locked token stream the vLLM-Omni data plane sees.

Timing differs from the current server for checkpoints trained with ``header_frames`` 0 or 1 (checkpoint-6000 is 0):
there the header is written between frames and the first word comes in the ``<|im_start|>`` frame, while the Phase-1
stage still writes the header one token per frame (4 extra frames before the first word). Writing it between frames
needs more than one sample per append (``BatchedSession`` in Stage 0, Phase 2).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

LISTEN = 'listen'
TEXT = 'text'
END = 'end'


@dataclass
class ReplyFraming:
    pad: int
    end_ids: frozenset[int]
    header_ids: tuple[int, ...]
    decode: Callable[[list[int]], str]
    in_header: bool = False
    reply: list[int] | None = None      # the open reply's ids (None: no reply open)
    sent_chars: int = 0

    def __post_init__(self):
        self.header_ids = tuple(int(i) for i in self.header_ids)
        if len(self.header_ids) < 1:
            raise ValueError('header_ids must start with <|im_start|>')
        self.end_ids = frozenset(int(i) for i in self.end_ids)

    @property
    def im_start(self) -> int:
        return self.header_ids[0]

    @property
    def header_last(self) -> int:
        return self.header_ids[-1]

    def feed(self, token: int) -> list[tuple[str, str]]:
        """One frame's token -> events: ``(LISTEN, '')``, ``(TEXT, delta)``, ``(END, '')``; header tokens give none."""
        token = int(token)
        if token == self.pad:
            return [(LISTEN, '')]
        if token in self.end_ids:
            self.in_header, self.reply, self.sent_chars = False, None, 0
            return [(END, '')]
        if token == self.im_start:
            # A new header; a reply still open (no <|im_end|>) is finished first, as _finish_reply('next_reply').
            events = [(END, '')] if self.reply is not None else []
            self.in_header, self.reply, self.sent_chars = True, None, 0
            if len(self.header_ids) == 1:
                self.in_header, self.reply = False, []
            return events
        if self.in_header:
            if token == self.header_last:
                self.in_header, self.reply, self.sent_chars = False, [], 0
            return []
        if self.reply is None:
            return []                    # text outside a reply: the current server does not show it either
        self.reply.append(token)
        text = self.decode(self.reply)
        if len(text) > self.sent_chars and not text.endswith('�'):
            delta, self.sent_chars = text[self.sent_chars:], len(text)
            return [(TEXT, delta)]
        return []

    def feed_all(self, tokens: Iterable[int]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for t in tokens:
            out += self.feed(t)
        return out


__all__ = ['END', 'LISTEN', 'TEXT', 'ReplyFraming']
