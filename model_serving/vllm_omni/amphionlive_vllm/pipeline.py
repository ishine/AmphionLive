"""AmphionLive pipeline topology for vLLM-Omni (imports vLLM-Omni; GPU host only).

Phase 1 is one stage: the Thinker (listen + write + yield; text out). Phase 2 adds stage 1, the dots.tts talker with
the streaming AudioVAE vocoder in the same stage (as VoxCPM2 keeps its VAE in its AR stage), fed per Thinker frame
over the shared-memory connector with the text token and its hidden state (the bridge reads it).
"""
from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

from . import MODEL_TYPE, ROOT_ARCH, THINKER_ARCH

AMPHIONLIVE_PIPELINE = PipelineConfig(
    model_type=MODEL_TYPE,
    model_arch=THINKER_ARCH,
    hf_architectures=(ROOT_ARCH,),
    duplex_plugin='amphionlive_vllm.duplex.AmphionLiveDuplexPlugin',
    # The deploy config (always passed with --deploy-config; it is not under vllm_omni/deploy) selects duplex.
    default_session_mode='turn',
    stages=(
        StagePipelineConfig(
            stage_id=0, model_stage='thinker', execution_type=StageExecutionType.LLM_AR, input_sources=(),
            final_output=True, final_output_type='text', owns_tokenizer=True, engine_output_type='latent',
            model_subdir='thinker', tokenizer_subdir='thinker', model_arch=THINKER_ARCH,
            supports_native_mrv2_data_plane=True,
            sampling_constraints={'detokenize': True},
            # Every position's embedding comes from model-owned state (fusion window, encoder frames, FrameFeedback):
            # a recompute preemption cannot rebuild it from token ids.
            recompute_preemption='fail',
        ),
    ),
)
