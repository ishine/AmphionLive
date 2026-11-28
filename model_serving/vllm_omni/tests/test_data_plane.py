"""The duplex plugin passes vllm-omni's own load checks, and the data plane projects frame tokens (CPU only)."""
from types import SimpleNamespace

import pytest

plugin_mod = pytest.importorskip('vllm_omni.engine.duplex.plugin')

from amphionlive_vllm.data_plane import AmphionLiveDataPlane
from amphionlive_vllm.pipeline import AMPHIONLIVE_PIPELINE as PIPELINE

PAD, END, HELLO = 7, 9, 42


class FakeTokenizer:
    eos_token_id = END
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return END if token == '<|im_end|>' else None

    def decode(self, ids, skip_special_tokens=True):
        return ''.join('你好' if i == HELLO else '' for i in ids)


def frame(request_id, token_id):
    return SimpleNamespace(request_id=request_id, outputs=[SimpleNamespace(token_ids=[1, 2, token_id])],
                           multimodal_output=None)


def test_plugin_passes_vllm_omni_load_checks():
    plugin = plugin_mod.load_duplex_plugin(PIPELINE.duplex_plugin, lambda *a: None)
    assert isinstance(plugin.data_plane, plugin_mod.DuplexDataPlane)
    assert plugin.plugin_id == 'amphionlive1'


def test_projection_listen_text_end():
    dp = AmphionLiveDataPlane(lambda *a: None)
    with pytest.raises(RuntimeError):
        list(dp.project({'data_plane_outputs': [frame('r', HELLO)]}))
    dp.configure_runtime({'al_pad_id': PAD}, tokenizer=FakeTokenizer())
    dp.begin_request('r')
    events = list(dp.project({'data_plane_outputs': [frame('r', PAD), frame('r', HELLO), frame('r', END)]}))
    assert [e['is_listen'] for e in events] == [True, False, False]
    assert events[1]['text'] == '你好' and events[2]['end_of_turn'] is True
    dp.mark_terminal('r')
    assert dp.is_terminal('r')
    dp.close_stream('r')
    assert not dp.is_terminal('r')


def test_token_contract_is_engine_scoped():
    dp = AmphionLiveDataPlane(lambda *a: None)
    dp.configure_runtime({'al_pad_id': PAD}, tokenizer=FakeTokenizer())
    dp.configure_runtime({'al_pad_id': PAD}, tokenizer=FakeTokenizer())
    with pytest.raises(ValueError):
        dp.configure_runtime({'al_pad_id': PAD + 1}, tokenizer=FakeTokenizer())
