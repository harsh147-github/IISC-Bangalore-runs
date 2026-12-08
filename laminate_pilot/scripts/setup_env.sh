#!/bin/bash
# Run once on the cluster login node, from laminate_pilot/.
set -e
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # pick the CUDA build of torch for your GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q tests
