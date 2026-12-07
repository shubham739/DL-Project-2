#!/usr/bin/env bash
# One-time environment setup on a Linux GPU machine, then download the base model.
#   bash setup_env.sh           -> .venv       (HF generate everywhere; the tested path)
#   bash setup_env.sh --vllm    -> .venv-vllm  (adds vLLM for fast GRPO sampling: python run_all.py --vllm)
# Hopper/Ampere (H100/A100): torch 2.6 + CUDA 12.4 (+ vLLM 0.8.5). Blackwell (B200) needs CUDA 12.8 builds:
# torch 2.7 (+ vLLM 0.9.2).
set -euo pipefail
cd "$(dirname "$0")"
VLLM=0; [[ "${1:-}" == "--vllm" ]] && VLLM=1
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [[ ${CC%%.*} -ge 10 ]]; then TORCH=2.7.0; CU=cu128; VLLM_VER=0.9.2; else TORCH=2.6.0; CU=cu124; VLLM_VER=0.8.5.post1; fi
VENV=.venv; [[ $VLLM == 1 ]] && VENV=.venv-vllm
echo "compute capability $CC -> torch $TORCH ($CU)$([[ $VLLM == 1 ]] && echo " + vllm $VLLM_VER") in $VENV"

command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv --python 3.11 "$VENV"
PIP=(uv pip install --python "$VENV/bin/python")
"${PIP[@]}" "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$CU"
[[ $VLLM == 1 ]] && "${PIP[@]}" "vllm==$VLLM_VER" "torch==$TORCH" --extra-index-url "https://download.pytorch.org/whl/$CU" --index-strategy unsafe-best-match
"${PIP[@]}" -r requirements.txt pandas matplotlib setuptools   # setuptools: vLLM/triton compile step
# vLLM pulls in the optional `kernels` package, whose current release needs a newer huggingface_hub than
# transformers 4.52.4 allows; transformers then fails on import. It is not needed, so remove it.
[[ $VLLM == 1 ]] && uv pip uninstall --python "$VENV/bin/python" kernels || true

"$VENV/bin/python" - <<'EOF'
import torch, transformers, trl, peft
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))
x = torch.randn(256, 256, device='cuda'); assert torch.isfinite(x @ x).all()   # fails here if the build lacks this GPU
print('transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__)
try:
    import vllm; print('vllm', vllm.__version__)
except ImportError:
    pass
from huggingface_hub import snapshot_download
print('model cached at', snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))
EOF
echo "ready: source $VENV/bin/activate"
