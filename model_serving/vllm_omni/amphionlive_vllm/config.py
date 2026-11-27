from transformers import PretrainedConfig


class AmphionLiveConfig(PretrainedConfig):
    """Root config of the packaged model directory (``package.py``): only the layout. Each stage reads its own
    subdirectory's config (the Thinker: MiMo's Qwen3.5 config plus an ``amphionlive`` section)."""
    model_type = 'amphionlive1'

    def __init__(self, thinker_subdir='thinker', talker_subdir='talker', checkpoint=None, **kw):
        self.thinker_subdir, self.talker_subdir, self.checkpoint = thinker_subdir, talker_subdir, checkpoint
        super().__init__(**kw)
