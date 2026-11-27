import numpy as np
import pytest

from amphionlive_vllm.append_plan import AppendState
from amphionlive_vllm.slots import FRAME_SAMPLES, SlotBatch

BLOCK = np.zeros(FRAME_SAMPLES, np.float32)


def state(**kw):
    return AppendState(pad=0, prompt_ids=[100, 101, 102], max_model_len=kw.pop('max_model_len', 64), **kw)


def test_first_append_is_prompt_then_frame_later_ones_one_frame():
    st = state()
    first = st.plan(1, BLOCK)
    assert first.token_ids == [100, 101, 102, 0]
    assert [s.auto for s in first.slots] == [False, False, False, True]
    second = st.plan(2, BLOCK)
    assert second.token_ids == [0] and second.slots[0].auto
    assert st.positions == 5 and st.frames == 2
    # the stage reads it back unchanged
    assert SlotBatch.from_fields(second.fields()).slots == second.slots


def test_inserts_are_prefilled_before_the_next_frame():
    st = state()
    st.plan(1, BLOCK)
    st.insert([7, 8])
    b = st.plan(2, BLOCK)
    assert b.token_ids == [7, 8, 0] and not b.slots[0].user
    assert st.plan(3, BLOCK).token_ids == [0]
    with pytest.raises(ValueError):
        st.insert([])


def test_appends_must_come_in_order_and_whole_blocks():
    st = state()
    with pytest.raises(ValueError, match='in order'):
        st.plan(2, BLOCK)
    with pytest.raises(ValueError, match='80 ms'):
        st.plan(1, BLOCK[:100])


def test_session_end_at_max_model_len():
    st = state(max_model_len=8)
    for seq in range(1, 5):
        st.plan(seq, BLOCK)                       # positions 4, 5, 6, 7 (each + 1 sampled <= 8)
    with pytest.raises(ValueError, match='max_model_len'):
        st.plan(5, BLOCK)


def test_second_frame_of_each_pair_waits_one_block():
    st = state()
    waits = []
    for seq in range(1, 7):
        st.plan(seq, BLOCK)
        waits.append(st.frame_wait_ms())
    assert waits == [0.0, 80.0, 0.0, 80.0, 0.0, 80.0]
