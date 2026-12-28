#!/usr/bin/env bash
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONUTF8=1 KMP_DUPLICATE_LIB_OK=TRUE
PY="${PY:-python3}"
STEP="$1"
case "$STEP" in
  prepare)
    OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" "$PY" -m trajconcept prepare --stage "$2"
    ;;
  work)
    STAGE="$2"
    PART="$3"
    PARTS="$4"
    PAR="${SLURM_CPUS_PER_TASK:-${CPUS:-$(nproc)}}"
    N=$("$PY" -m trajconcept count --stage "$STAGE")
    LOGS="$("$PY" -c "from trajconcept.config import stage_dir; import os; print(stage_dir(os.environ.get('TRAJ_PRESET', 'full'), '$STAGE'))")/logs"
    mkdir -p "$LOGS"
    seq 0 $((N - 1)) | awk -v p="$PART" -v m="$PARTS" '$1 % m == p' | \
      xargs -P "$PAR" -I{} sh -c "\"$PY\" -m trajconcept task --stage $STAGE --index {} > \"$LOGS/task_{}.log\" 2>&1"
    "$PY" -m trajconcept status --stage "$STAGE"
    true
    ;;
  select)
    "$PY" -m trajconcept status --stage dev || { echo "development stage is incomplete: run bash run.sh again"; exit 1; }
    "$PY" -m trajconcept select
    ;;
  report)
    "$PY" -m trajconcept status --stage final || echo "warning: final stage is incomplete, the report uses the finished runs"
    "$PY" -m trajconcept report
    ;;
  *)
    echo "unknown step $STEP"
    exit 1
    ;;
esac
