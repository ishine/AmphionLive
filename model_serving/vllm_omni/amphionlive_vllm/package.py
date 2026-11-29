"""Build the directory ``vllm serve`` is pointed at, from the three base models and a FlexiSLM checkpoint, without
copying any weights (symlinks; the LoRA merge happens when the Thinker stage loads).

    python -m amphionlive_vllm.package --config ../config/model.yaml --checkpoint /path/to/checkpoint --out /data/al-served \
        --speech-delay-frames 0          # the run settings flags of batched_server: pass what its launch passes

Layout (each vLLM-Omni stage reads its own subdirectory, ``model_subdir`` in ``pipeline.py``)::

    <out>/config.json            model_type amphionlive1: names the subdirectories (AmphionLiveConfig)
    <out>/thinker/config.json    MiMo's config, architectures -> AmphionLiveThinker, plus an "amphionlive" section:
                                 checkpoint path, encoder path, fusion / frame settings, LoRA settings
    <out>/thinker/*.safetensors  -> MiMo as released (vLLM streams them; LoRA merged in AmphionLiveThinker.load_weights)
    <out>/thinker/tokenizer*     -> MiMo's tokenizer files
    <out>/talker/                -> dots.tts-soar (Phase 2 reads the checkpoint's dots_core.pt / bridge.pt over it)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import MODEL_TYPE, ROOT_ARCH, THINKER_ARCH, ensure_serving_path
from .weights import checkpoint_metadata

RUN_FLAGS = {'speech_delay_frames': ('auto', '0', '1', '2'), 'header_frames': ('auto', '0', '1', 'full'),
             'talker_number_words': ('auto', 'on', 'off')}

MIMO_LINK_SUFFIXES = ('.safetensors', '.json', '.txt', '.model', '.jinja', '.py')
# copied and rewritten rather than linked
MIMO_SKIP = {'config.json'}


def resolve(path: str, base: Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def run_section(cfg: dict, checkpoint: Path, *, config: str = '', **flags: str) -> dict:
    """``header_frames``, ``talker_number_words``, ``speech_delay_frames`` exactly as ``batched_server`` resolves them
    (``amphionlive1.run_settings``): the run's ``train_config.yaml`` (else ``cfg``), the checkpoint's ``serving.yaml``,
    then the explicit flags (``RUN_FLAGS``, default ``auto``). Not the checkpoint's ``duplex_config.json``: the server
    does not read its run settings from there."""
    unknown = set(flags) - set(RUN_FLAGS)
    if unknown:
        raise TypeError(f'unknown run settings {sorted(unknown)}')
    for key, value in flags.items():
        if value not in RUN_FLAGS[key]:
            raise ValueError(f'{key} must be one of {RUN_FLAGS[key]}, got {value!r}')
    ensure_serving_path()
    from amphionlive1.run_settings import run_settings
    args = SimpleNamespace(checkpoint=str(checkpoint), config=str(config),
                           **{k: flags.get(k, 'auto') for k in RUN_FLAGS})
    settings, source = run_settings(args, cfg)
    return dict(settings, run_settings_source=source)


def amphion_section(cfg: dict, checkpoint: Path, encoder_path: Path, mimo_path: Path,
                    run: dict | None = None) -> dict:
    """What AmphionLiveThinker needs beyond MiMo's own config. Same defaults as amphionlive1.model.load_model; the
    run settings as ``run_section`` (pass its result to keep the flags)."""
    meta = checkpoint_metadata(checkpoint)
    has_lm = (checkpoint / 'lm.pt').is_file()
    if not has_lm and not (meta.get('thinker_lora') and (checkpoint / 'lora.pt').is_file()):
        raise FileNotFoundError(f'{checkpoint} has neither lm.pt nor lora.pt with thinker_lora in duplex_config.json')
    for name in ('audio_proj.pt', 'heads.pt'):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(f'{checkpoint / name} missing')
    out = {
        'checkpoint': str(checkpoint),
        'mimo_path': str(mimo_path),              # thinker_lora_base checks an ASR-LoRA base against its name
        'encoder_path': str(encoder_path),
        'att_context_size': list(cfg.get('att_context_size', [56, 1])),
        'encoder_prime_frames': int(cfg.get('encoder_prime_frames', 76)),
        'fusion_dim': int(cfg.get('fusion_dim', 1024)),
        'fusion_window_frames': int(cfg.get('fusion_window_frames', 38)),
        'call_after_reply': bool(meta.get('fused_call_after_reply')),
        'frame_ms': 80,
        'input_sample_rate': 16000,
        'thinker_weights': 'lm.pt' if has_lm else 'lora.pt',
    }
    out.update(run if run is not None else run_section(cfg, checkpoint))
    if not has_lm:
        out['thinker_lora'] = {k: meta['thinker_lora'][k] for k in ('rank', 'alpha')}
        if cfg.get('thinker_base'):
            out['thinker_base'] = str(cfg['thinker_base'])
        if meta.get('init_from'):
            out['init_from'] = str(meta['init_from'])
    return out


def thinker_config(mimo_config: dict, section: dict) -> dict:
    c = dict(mimo_config)
    if 'text_config' not in c:
        raise ValueError('expected the released MiMo config (Qwen3_5ForConditionalGeneration with text_config)')
    c['architectures'] = [THINKER_ARCH]
    c['amphionlive'] = section
    return c


def root_config(section: dict) -> dict:
    return {'model_type': MODEL_TYPE, 'architectures': [ROOT_ARCH], 'thinker_subdir': 'thinker',
            'talker_subdir': 'talker', 'checkpoint': section['checkpoint']}


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        raise FileExistsError(f'{dst} exists and is not a link to {src}')
    dst.symlink_to(src)


def build(out: Path, *, mimo_path: Path, checkpoint: Path, encoder_path: Path, dots_path: Path | None,
          cfg: dict, run: dict | None = None) -> dict:
    out, mimo_path, checkpoint = Path(out), Path(mimo_path), Path(checkpoint)
    section = amphion_section(cfg, checkpoint, Path(encoder_path), mimo_path, run=run)
    mimo = json.loads((mimo_path / 'config.json').read_text())
    thinker = out / 'thinker'
    thinker.mkdir(parents=True, exist_ok=True)
    for f in sorted(mimo_path.iterdir()):
        if f.is_file() and f.suffix in MIMO_LINK_SUFFIXES and f.name not in MIMO_SKIP:
            _link(f.resolve(), thinker / f.name)
    (thinker / 'config.json').write_text(json.dumps(thinker_config(mimo, section), indent=2) + '\n')
    if dots_path is not None:
        _link(Path(dots_path).resolve(), out / 'talker')
    root = root_config(section)
    (out / 'config.json').write_text(json.dumps(root, indent=2) + '\n')
    return root


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Build the vLLM-Omni model directory for AmphionLive-V1')
    ap.add_argument('--config', type=Path, required=True, help='model_serving/config/model.yaml')
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    for key, choices in RUN_FLAGS.items():
        ap.add_argument('--' + key.replace('_', '-'), choices=choices, default='auto',
                        help="as batched_server's flag of the same name (the live launch passes --speech-delay-frames 0)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    base = a.config.resolve().parents[1]          # relative paths in model.yaml are read from model_serving/
    checkpoint = a.checkpoint.resolve()
    run = run_section(cfg, checkpoint, config=str(a.config), **{k: getattr(a, k) for k in RUN_FLAGS})
    build(a.out, mimo_path=resolve(cfg['mimo_path'], base), checkpoint=checkpoint,
          encoder_path=resolve(cfg['encoder_path'], base),
          dots_path=resolve(cfg['dots_path'], base) if cfg.get('dots_path') else None, cfg=cfg, run=run)
    print(f'wrote {a.out} (run settings {({k: run[k] for k in RUN_FLAGS})} from {run["run_settings_source"]})')


if __name__ == '__main__':
    main()
