"""AmphionLive-V1 (``amphionlive1``) served as one vLLM-Omni model. Phase 1: skeleton, see
docs/models/amphionlive1/vllm-omni-port.md.

    vllm serve <packaged model dir> --omni --deploy-config amphionlive_vllm/deploy/amphionlive1_thinker_1gpu.yaml

``register`` is the ``vllm.general_plugins`` / ``vllm_omni.general_plugins`` entry point. It must stay cheap and safe to
call many times and in processes without vLLM-Omni (vLLM's own workers import it too), so every heavy import is inside.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = '0.0.1'

MODEL_TYPE = 'amphionlive1'
ROOT_ARCH = 'AmphionLiveForConditionalGeneration'   # architectures[] of the packaged root config.json
THINKER_ARCH = 'AmphionLiveThinker'                 # stage 0
TALKER_ARCH = 'AmphionLiveDotsTalker'               # stage 1 (Phase 2: dots.tts + AudioVAE vocoder)

_done = False


def serving_root() -> Path:
    """``model_serving/``: the plugin reuses ``amphionlive1`` (fusion, yield head, encoder) from there instead of a copy,
    so the vLLM path and the current server run the same module code. ``AMPHIONLIVE_SERVING_ROOT`` overrides it."""
    return Path(os.environ.get('AMPHIONLIVE_SERVING_ROOT', Path(__file__).resolve().parents[2]))


def ensure_serving_path() -> None:
    # Appended, not prepended: model_serving/ also holds this plugin's own folder, ``vllm_omni/`` (no __init__.py),
    # which must never shadow the real vllm_omni package.
    root = str(serving_root())
    if root not in sys.path:
        sys.path.append(root)


def register() -> None:
    global _done
    if _done:
        return
    _done = True
    try:
        from transformers import AutoConfig
        from .config import AmphionLiveConfig
        try:
            AutoConfig.register(AmphionLiveConfig.model_type, AmphionLiveConfig)
        except ValueError:      # already registered in this process
            pass
    except ImportError:
        pass
    try:
        from vllm import ModelRegistry
    except ImportError:         # CPU unit tests, tooling: nothing to register
        return
    if THINKER_ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(THINKER_ARCH, 'amphionlive_vllm.thinker:AmphionLiveThinker')
    try:
        from vllm.model_executor.models.registry import _LazyRegisteredModel
        from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, register_pipeline
        from vllm_omni.model_executor.models.registry import OmniModelRegistry
    except ImportError:         # plain vLLM without the Omni layer
        return
    OmniModelRegistry.models.setdefault(
        THINKER_ARCH, _LazyRegisteredModel(module_name='amphionlive_vllm.thinker', class_name='AmphionLiveThinker'))
    from .pipeline import AMPHIONLIVE_PIPELINE
    if AMPHIONLIVE_PIPELINE.model_type not in OMNI_PIPELINES:
        register_pipeline(AMPHIONLIVE_PIPELINE)
