"""CPU-only: real checkpoint through the plugin's weight path + real tokenizer through the data plane."""
import json, sys, time
from pathlib import Path
import torch
torch.set_num_threads(4)
from safetensors import safe_open
from amphionlive_vllm import weights as W
from amphionlive_vllm.data_plane import AmphionLiveDataPlane

served = Path(sys.argv[1]); th = served / 'thinker'
cfg = json.load(open(th / 'config.json'))['amphionlive']; ckpt = Path(cfg['checkpoint'])
idx = json.load(open(th / 'model.safetensors.index.json'))['weight_map']
def base():
    for f in sorted(set(idx.values())):
        with safe_open(str(th / f), 'pt') as s:
            for k in s.keys():
                yield k, s.get_tensor(k)
t = time.time(); n = bad = 0; names = set(); params = set()
for name, w in W.thinker_lm_weights(base(), ckpt, cfg):
    n += 1; names.add(name)
    if not torch.isfinite(w.float()).all(): bad += 1
    params.add(W.vllm_param_name(name)[0])
print(f'thinker LM tensors {n} (base {len(idx)}), non-finite {bad}, vllm params {len(params)}, {time.time()-t:.0f}s')
lm_base = {W.lm_name(k) for k in idx if W.lm_name(k)}
print('LM names vs base (lm_name): missing', len(lm_base - names), 'extra', len(names - lm_base), sorted(names - lm_base)[:3])
heads = list(W.head_weights(ckpt)); comps = {W.route(k)[0] for k, _ in heads}
print('head tensors', len(heads), 'components', sorted(comps))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(th))
dp = AmphionLiveDataPlane(lambda *a: None); dp.configure_runtime({'al_pad_id': tok.pad_token_id}, tokenizer=tok)
print('pad', tok.pad_token_id, repr(tok.convert_ids_to_tokens(tok.pad_token_id)), 'end ids', sorted(dp._end_ids), [tok.convert_ids_to_tokens(i) for i in sorted(dp._end_ids)])
from types import SimpleNamespace as NS
ids = tok.encode('你好，我在。', add_special_tokens=False)
outs = [NS(request_id='r', outputs=[NS(token_ids=[i])], multimodal_output=None) for i in [tok.pad_token_id] + ids + sorted(dp._end_ids)[:1]]
ev = list(dp.project({'data_plane_outputs': outs}))
print('events', [('listen' if e['is_listen'] else 'end' if e['end_of_turn'] else e['text']) for e in ev])
