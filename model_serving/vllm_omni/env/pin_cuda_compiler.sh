#!/usr/bin/env bash
# Pin the CUDA compiler of a vLLM-Omni 0.34 venv to torch's toolkit (13.0), so FlashInfer's JIT sampling kernels build
# and VLLM_USE_FLASHINFER_SAMPLER=0 is no longer needed. Idempotent; touches only the given venv.
#
#   bash model_serving/vllm_omni/env/pin_cuda_compiler.sh /path/to/venv334
#   PIP_INDEX_URL=https://pypi.org/simple bash ... /path/to/venv   # another index (default: the Tencent mirror)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV=${1:?usage: pin_cuda_compiler.sh <venv>}
PY="$VENV/bin/python"
INDEX=${PIP_INDEX_URL:-https://mirrors.cloud.tencent.com/pypi/simple}
[[ -x "$PY" ]] || { echo "no python at $PY" >&2; exit 1; }

"$PY" -m pip install -i "$INDEX" -c "$HERE/constraints-vllm-omni-0.34.txt" "cuda-toolkit[nvcc,crt,nvvm]==13.0.3"

# Check: compiler, crt headers and runtime from one toolkit, and torch built for it.
"$PY" - <<'PYCHECK'
from importlib.metadata import version
import sys
want = {'nvidia-cuda-nvcc': '13.0.', 'nvidia-cuda-crt': '13.0.', 'nvidia-nvvm': '13.0.', 'nvidia-cuda-runtime': '13.0.'}
got = {name: version(name) for name in want}
bad = {n: v for n, v in got.items() if not v.startswith(want[n])}
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, '|', ', '.join(f'{n} {v}' for n, v in got.items()))
if bad or not str(torch.version.cuda).startswith('13.0'):
    sys.exit(f'CUDA versions disagree: {bad or torch.version.cuda}')
PYCHECK
echo "pinned. Clear the FlashInfer JIT cache (FLASHINFER_WORKSPACE_BASE) once, then start without VLLM_USE_FLASHINFER_SAMPLER=0."
