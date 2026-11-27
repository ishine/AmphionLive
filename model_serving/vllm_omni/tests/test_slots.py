"""The plugin <-> stage slot contract, the worker-side frame feedback and the encoder frame clock."""
import numpy as np
import pytest

from amphionlive_vllm import slots as S

PAD, START, END, WORD = 0, 1, 2, 7


def test_slot_rules():
    with pytest.raises(ValueError):
        S.Slot(3, closed=True)                     # closed needs a user frame
    with pytest.raises(ValueError):
        S.Slot(3, yield_in=True)
    with pytest.raises(ValueError):
        S.Slot(-1)
    with pytest.raises(ValueError):
        S.Slot(True)
    with pytest.raises(ValueError):
        S.Slot(3, auto=True)
    assert S.tool_slot(5, word_step=True).bias == float('-inf')


def test_fields_round_trip_with_pcm():
    pcm = np.random.default_rng(0).standard_normal(S.FRAME_SAMPLES).astype(np.float32)
    batch = S.SlotBatch(S.prompt_slots([10, 11]) + [S.live_frame_slot(PAD)], seq=1, pcm=pcm, meta={'mode': 'qa'})
    f = batch.fields()
    assert f['al_tokens'] == [10, 11, PAD] and f['al_auto'] == [False, False, True] and f['mode'] == 'qa'
    back = S.SlotBatch.from_fields(f)
    assert back.slots == batch.slots and back.seq == 1 and back.meta == {'mode': 'qa'}
    assert np.array_equal(back.pcm, pcm)


def test_fields_round_trip_with_replayed_encoder_frames():
    frames = np.random.default_rng(1).standard_normal((2, S.ENCODER_DIM)).astype(np.float32)
    slots = [S.frame_slot(PAD, yield_in=False, closed=True), S.frame_slot(WORD, yield_in=False, closed=False, bias=-1.5)]
    back = S.SlotBatch.from_fields(S.SlotBatch(slots, seq=4, user_frames=frames).fields())
    assert np.array_equal(back.user_frames, frames) and back.sampled_bias == -1.5


def test_batch_validation():
    with pytest.raises(ValueError, match='at least one'):
        S.SlotBatch([], seq=1)
    with pytest.raises(ValueError, match='carries none'):
        S.SlotBatch([S.live_frame_slot(PAD)], seq=1)
    with pytest.raises(ValueError, match='whole 80 ms'):
        S.SlotBatch([S.live_frame_slot(PAD)], seq=1, pcm=np.zeros(1000, np.float32))
    with pytest.raises(ValueError, match='user_frames'):
        S.SlotBatch([S.live_frame_slot(PAD)], seq=1, user_frames=np.zeros((2, S.ENCODER_DIM), np.float32))
    with pytest.raises(ValueError, match='seq'):
        S.SlotBatch(S.prompt_slots([1]), seq=0)
    f = S.SlotBatch(S.prompt_slots([1, 2]), seq=1).fields()
    f['al_bias'] = [0.0]
    with pytest.raises(ValueError, match='lengths'):
        S.SlotBatch.from_fields(f)


def feedback(**kw):
    return S.FrameFeedback(pad=PAD, im_start=START, im_end=END, **kw)


def test_listening_frames_are_closed_pad_frames():
    fb = feedback(pad_bias=-1.5)
    for _ in range(3):
        slot = fb.next_slot()
        assert (slot.token, slot.closed, slot.yield_in, slot.bias) == (PAD, True, False, -1.5)
        assert fb.observe(PAD, 0.9) is False       # not speaking: the yield head is ignored


def test_reply_opens_on_im_start_and_closes_after_im_end():
    fb = feedback(pad_bias=-1.5)
    fb.next_slot()
    fb.observe(START, 0.0)
    s = fb.next_slot()                             # input <|im_start|>: open, not closed, no pad bias
    assert (s.token, s.closed, s.bias) == (START, False, 0.0)
    fb.observe(WORD, 0.0)
    assert fb.next_slot().closed is False
    fb.observe(PAD, 0.0)                           # a pad inside a reply: that slot is closed (user carrier)
    s = fb.next_slot()
    assert (s.token, s.closed) == (PAD, True)
    fb.observe(END, 0.0)
    s = fb.next_slot()                             # input <|im_end|>: still open for this slot, closed after it
    assert (s.token, s.closed) == (END, False)
    fb.observe(PAD, 0.0)
    s = fb.next_slot()
    assert (s.token, s.closed, s.bias) == (PAD, True, -1.5)


def test_yield_is_consumed_on_the_next_frame_then_listening_resumes():
    fb = feedback(yield_window=3, yield_threshold=0.25)
    fb.next_slot()
    fb.observe(START, 0.0)
    fb.next_slot()
    assert fb.observe(WORD, 0.1) is False          # 1 - 0.9 = 0.1 < 0.25
    fb.next_slot()
    assert fb.observe(WORD, 0.2) is True           # 1 - 0.9 * 0.8 = 0.28 >= 0.25
    s = fb.next_slot()
    assert (s.token, s.yield_in, s.closed) == (PAD, True, False)
    assert fb.observe(WORD, 0.99) is False         # a consumed frame writes pad and cannot yield again
    s = fb.next_slot()
    assert (s.token, s.yield_in, s.closed) == (PAD, False, True)


def test_encoder_clock_matches_live_encoder_docstring():
    # live_encoder.py: "Encoder frame k (k odd) is ready once padded sample 1280 k + 256 has arrived"
    clock = S.EncoderClock(user_lag=0)
    for k in (1, 3, 5, 77):
        assert clock.frames_ready(1280 * k + 256) == k + 1
        assert clock.frames_ready(1280 * k + 255) == k - 1


def test_encoder_clock_keeps_one_frame_per_block_schedulable():
    clock = S.EncoderClock(user_lag=1)
    ready = [clock.frames_ready(1280 * n) for n in range(1, 9)]
    assert ready == [2, 2, 4, 4, 6, 6, 8, 8]
    assert all(r >= n for n, r in enumerate(ready, start=1))
