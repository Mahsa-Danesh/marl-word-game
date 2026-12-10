#!/usr/bin/env bash
# One-time setup (Linux with an NVIDIA GPU; tested on Ubuntu with 2x RTX 4090).
# PyTorch wheels ship their own CUDA runtime, so the system CUDA toolkit is not needed
# (the 610 driver supports it). Run from the repository root:  bash setup.sh
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch            # default PyPI wheel includes CUDA; check below
pip install -r requirements.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
python -m pytest -q tests
echo "OK. Next: huggingface-cli login (only if the models ask for it), then see README.md, "Reproducing the experiments"."
