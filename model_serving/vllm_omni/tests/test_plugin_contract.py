"""Class attributes the vLLM-Omni 0.34 runtime reads from the plugin and the Thinker before any request (CPU only).

duplex.py and thinker.py import vLLM, so their class bodies are read from the source here; the GPU node checks the
same through ``load_duplex_plugin`` (test_data_plane.py)."""
import ast
from pathlib import Path

import numpy as np
import pytest

from amphionlive_vllm import deploy as D
from amphionlive_vllm.append_plan import AppendState
from amphionlive_vllm.slots import FRAME_SAMPLES

PKG = Path(__file__).resolve().parents[1] / 'amphionlive_vllm'


def class_attrs(module: str, cls: str) -> dict[str, ast.expr]:
    tree = ast.parse((PKG / f'{module}.py').read_text())
    (node,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    out = {}
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = stmt.value
    return out


def test_plugin_declares_the_80ms_silence_unit():
    # vllm_omni DuplexModelPlugin.silence_unit_payload (warmup, turn continuation) sends this many zero samples
    # through plan_append; the default (16000) fails AppendState / decode_pcm_f32le(exact_frame=True).
    attrs = class_attrs('duplex', 'AmphionLiveDuplexPlugin')
    assert ast.unparse(attrs['silence_continuation_samples']) == 'FRAME_SAMPLES'
    assert ast.literal_eval(attrs['silence_continuation_sample_rate_hz']) == 16000
    assert FRAME_SAMPLES == 1280 == D.FRAME_SAMPLES


def test_one_silence_unit_is_one_append():
    state = AppendState(pad=0, prompt_ids=[1, 2, 3], max_model_len=64)
    batch = state.plan(1, np.zeros(FRAME_SAMPLES, dtype=np.float32))
    assert len(batch.slots) == 4 and batch.slots[-1].auto
    with pytest.raises(ValueError, match='one append is one 80 ms block'):
        AppendState(pad=0, prompt_ids=[1], max_model_len=64).plan(1, np.zeros(16000, dtype=np.float32))


def test_only_the_speaking_profile_holds_clients_for_warmup():
    # The startup warmup waits for response.output_audio.delta; the thinker profile never sends audio.
    assert D.build(D.DeployParams(), 'thinker')['duplex_session']['warmup_frames'] == 0
    assert D.build(D.DeployParams(), 'full')['duplex_session']['warmup_frames'] == 2


def self_assignments(module: str, cls: str, method: str) -> dict[str, ast.expr]:
    tree = ast.parse((PKG / f'{module}.py').read_text())
    (node,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    (fn,) = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method]
    return {t.attr: stmt.value for stmt in ast.walk(fn) if isinstance(stmt, ast.Assign) for t in stmt.targets
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}


def test_thinker_keeps_full_cuda_graphs():
    # vllm_omni OmniGPUModelRunner drops FULL graphs for a model with multimodal outputs unless its forward is
    # declared tensor-returning (_needs_capture_tensor_unwrap); AmphionLiveThinker.forward returns the LM's hidden
    # states and postprocess builds the outputs.
    attrs = self_assignments('thinker', 'AmphionLiveThinker', '__init__')
    assert ast.literal_eval(attrs['have_multimodal_outputs']) is True
    assert ast.literal_eval(attrs['mrv2_forward_returns_tensor']) is True
    assert 'supports_mrv2_full_graph_aux_outputs' not in attrs and '_returns_tuple' not in attrs


@pytest.mark.parametrize('module', ['thinker', 'duplex'])
def test_worker_loggers_are_under_vllm(module):
    # vLLM configures a handler for the "vllm" logger tree only.
    src = (PKG / f'{module}.py').read_text()
    assert "init_logger(f'vllm.{__name__}')" in src
