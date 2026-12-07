#!/usr/bin/env bash
# One-time environment setup on a Linux GPU machine: a venv with PyTorch (CUDA 12.4 wheels) and the pinned
# starter-kit libraries, then download the base model so the pipeline does not wait on it.
#   bash setup_env.sh && source .venv/bin/activate && python run_all.py --quick
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
PY=${PYTHON:-python3}
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  uv pip install --python .venv/bin/python -r requirements.txt pandas matplotlib
else
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  .venv/bin/pip install -q -r requirements.txt pandas matplotlib
fi
.venv/bin/python - <<'EOF'
import torch, transformers, trl, peft
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))
print('transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__)
from huggingface_hub import snapshot_download
print('model cached at', snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))
EOF
