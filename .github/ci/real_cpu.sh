#!/usr/bin/env bash
set -euo pipefail

python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
python -m pip install -r tests/requirements-real-cpu.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m pip freeze > artifacts/real-cpu-installed.txt

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
model=$(python - <<'PYMODEL'
from huggingface_hub import snapshot_download

print(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",
                        revision="7ae557604adf67be50417f59c2c2f167def9a775",
                        allow_patterns=["*.json", "model.safetensors"]))
PYMODEL
)
python -m tests.manual.real_cpu "$model" --report artifacts/real-cpu.json "$@"
