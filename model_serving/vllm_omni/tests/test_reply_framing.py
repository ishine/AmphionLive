"""Reply framing: the header the Thinker writes is not reply text; text deltas are the reply's joint decode (CPU)."""
import pytest

from amphionlive_vllm.reply_framing import END, LISTEN, TEXT, ReplyFraming

# A byte-level vocabulary like MiMo's: one Chinese character can take two tokens.
PAD, IM_START, IM_END, ASSISTANT, NL, THINK, UNTHINK = 0, 1, 2, 3, 4, 5, 6
VOCAB = {PAD: b'', IM_START: b'', IM_END: b'', ASSISTANT: b'assistant', NL: b'\n', THINK: b'<think>',
         UNTHINK: b'</think>', 10: '好的'.encode(), 11: '，'.encode(), 12: '请'.encode(),
         13: '好'.encode()[:2], 14: '好'.encode()[2:], 15: '。'.encode()}
HEADER = (IM_START, ASSISTANT, NL, THINK, UNTHINK)       # layout.header_ids for MiMo's template


def decode(ids):
    return b''.join(VOCAB[i] for i in ids).decode('utf-8', errors='replace')


def framing(header=HEADER):
    return ReplyFraming(pad=PAD, end_ids=frozenset({IM_END}), header_ids=header, decode=decode)


def texts(events):
    return ''.join(t for kind, t in events if kind == TEXT)


def test_the_header_is_not_reply_text():
    # What the 11-28 GPU run showed per frame (rt-n1): the transcript started with "assistant\n<think></think>".
    f = framing()
    events = f.feed_all([PAD, PAD, IM_START, ASSISTANT, NL, THINK, UNTHINK, 10, 11, 12, IM_END, PAD])
    assert texts(events) == '好的，请'
    assert [k for k, _ in events] == [LISTEN, LISTEN, TEXT, TEXT, TEXT, END, LISTEN]


def test_header_frames_give_no_event():
    f = framing()
    assert f.feed(IM_START) == [] and f.feed(ASSISTANT) == [] and f.feed(NL) == []
    assert f.feed(THINK) == [] and f.feed(UNTHINK) == []
    assert f.feed(10) == [(TEXT, '好的')]


def test_a_split_character_waits_for_its_last_token():
    # BatchedSession holds a delta back while the joint decode ends in U+FFFD; per-token decode would send two.
    f = framing()
    f.feed_all(HEADER)
    assert f.feed(13) == []
    assert f.feed(14) == [(TEXT, '好')]
    assert f.feed(15) == [(TEXT, '。')]


def test_every_reply_opens_with_its_own_header():
    f = framing()
    first = f.feed_all(list(HEADER) + [10, IM_END])
    second = f.feed_all([PAD] + list(HEADER) + [12, IM_END])
    assert texts(first) == '好的' and texts(second) == '请'


def test_text_outside_a_reply_is_not_shown():
    f = framing()
    assert f.feed(10) == []                 # no <|im_start|> header before it: the current server drops it too
    assert f.feed_all([IM_START, ASSISTANT]) == []
    assert f.feed(10) == []                 # still inside the header


def test_a_new_header_finishes_an_unclosed_reply():
    f = framing()
    f.feed_all(list(HEADER) + [10])
    assert f.feed(IM_START) == [(END, '')]
    assert texts(f.feed_all(list(HEADER[1:]) + [12])) == '请'


def test_pad_inside_a_reply_is_listen_and_keeps_the_reply():
    f = framing()
    events = f.feed_all(list(HEADER) + [10, PAD, 11])
    assert [k for k, _ in events] == [TEXT, LISTEN, TEXT] and texts(events) == '好的，'


def test_header_is_required():
    with pytest.raises(ValueError):
        framing(header=())
