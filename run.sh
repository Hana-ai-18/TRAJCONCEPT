#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TRAJ_PRESET="${PRESET:-full}"
export PYTHONUTF8=1 KMP_DUPLICATE_LIB_OK=TRUE CUDA_VISIBLE_DEVICES=""

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
else
  if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/python -m pip install -r requirements.txt
  fi
  PY="$PWD/.venv/bin/python"
fi
export PY

if [ "${1:-}" = "status" ]; then
  "$PY" -m trajconcept status --stage dev || true
  "$PY" -m trajconcept status --stage final || true
  exit 0
fi

"$PY" -m trajconcept download
"$PY" -m pytest -q tests

if command -v sbatch > /dev/null 2>&1 && [ "${LOCAL:-0}" != "1" ]; then
  bash scripts/submit.sh
else
  bash scripts/local.sh
fi
