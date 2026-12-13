#!/usr/bin/env bash
set -euo pipefail

serve=false
if [[ ${1:-} == --serve ]]; then
  serve=true
  shift
fi

python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
python -m pip install -r tests/requirements-real-cpu.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m pip freeze > artifacts/real-cpu-installed.txt

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
model=$(python - <<'PYMODEL'
from huggingface_hub import snapshot_download
from tests.manual.real_cpu import MODEL_ID, REVISION

print(snapshot_download(MODEL_ID,
                        revision=REVISION,
                        allow_patterns=["*.json", "model.safetensors", "chat_template.jinja"]))
PYMODEL
)
python -m tests.manual.real_cpu "$model" --report artifacts/real-cpu.json --reference-output artifacts/real-cpu-reference.json "$@"
if ! "$serve"; then
  python -m nanoxpu evolve campaign "$model" --reference artifacts/real-cpu-reference.json --output artifacts/real-cpu-campaign
  python -m nanoxpu evolve campaign "$model" --reference artifacts/real-cpu-reference.json --output artifacts/real-cpu-programs \
    --provider tests/manual/cpu_gqa_page_view.py --provider tests/manual/cpu_gqa_full_pages.py
  python -m nanoxpu evolve campaign "$model" --reference artifacts/real-cpu-reference.json --output artifacts/real-cpu-feedback \
    --proposer tests/manual/cpu_feedback.py --rounds 2
  python - <<'PYRESULT'
import hashlib
import json
from pathlib import Path

root = Path("artifacts/real-cpu-programs")
trials = json.loads((root / "trials.json").read_text())
assert len(trials) == 3 and all(row["correct"] for row in trials), trials
winner = json.loads((root / "selection.json").read_text())["selected"]
receipt = json.loads((root / winner / "cold.json").read_text())
assert receipt["identity"] == winner and receipt["status"] == "cold_verified"

root = Path("artifacts/real-cpu-feedback")
bad, fixed = json.loads((root / "trials.json").read_text())
assert bad["outcome"] == "rejected" and bad["baseline_verified"]
assert fixed["outcome"] == "cold_verified" and fixed["source_sha256"] != bad["source_sha256"]
assert json.loads((root / "2/request.json").read_text())["previous"] == bad
result = json.loads((root / "selection.json").read_text())
assert result["tested"] == 2 and result["selected"] == fixed["identity"] != result["baseline"]
receipt = json.loads((root / "2" / result["selected"] / "cold.json").read_text())
assert receipt["identity"] == result["selected"] and receipt["status"] == "cold_verified"
assert receipt["cases"] == 2 and receipt["reference_sha256"] == hashlib.sha256((root / "reference.json").read_bytes()).hexdigest()
PYRESULT
fi
if "$serve"; then
  NANO_XPU_REAL_CPU_MODEL="$model" NANO_XPU_REAL_CPU_REPORT=artifacts/real-cpu.json \
    python -m pytest -q tests/integration/real_cpu_serve.py --strict-markers \
      --junitxml=artifacts/real-cpu-serve.xml --basetemp=artifacts/real-cpu-serve
  python .github/ci/check_junit.py artifacts/real-cpu-serve.xml
fi
