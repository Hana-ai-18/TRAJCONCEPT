#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
N_JOBS="${N_JOBS:-3}"
CPUS="${CPUS:-8}"
MEM="${MEM:-32G}"
TIME_PREP="${TIME_PREP:-0-04:00:00}"
TIME_DEV="${TIME_DEV:-0-12:00:00}"
TIME_FINAL="${TIME_FINAL:-3-00:00:00}"
COMMON=(--export=ALL --kill-on-invalid-dep=yes)
[ -n "${SLURM_PARTITION:-}" ] && COMMON+=(--partition="$SLURM_PARTITION")
[ -n "${SLURM_QOS:-}" ] && COMMON+=(--qos="$SLURM_QOS")
[ -n "${SLURM_ACCOUNT:-}" ] && COMMON+=(--account="$SLURM_ACCOUNT")
if [ -n "${SLURM_EXTRA:-}" ]; then
  read -r -a EXTRA <<< "$SLURM_EXTRA"
  COMMON+=("${EXTRA[@]}")
fi
ME="${USER:-$(whoami)}"
if squeue -h -u "$ME" -o %j 2>/dev/null | grep -q '^traj_'; then
  echo "jobs from an earlier submission are still queued or running (squeue -u $ME); wait or cancel them first"
  exit 1
fi
mkdir -p slurm_logs
submit() {
  local name="$1" time="$2" cpus="$3" dep="$4"
  shift 4
  local args=("${COMMON[@]}" --parsable --job-name="traj_$name" --time="$time" --cpus-per-task="$cpus" --mem="$MEM"
              --output="slurm_logs/${name}_%j.out")
  [ -n "$dep" ] && args+=(--dependency="$dep")
  sbatch "${args[@]}" scripts/job.sh "$@"
}
workers() {
  local stage="$1" time="$2" dep="$3" ids=""
  for ((p = 0; p < N_JOBS; p++)); do
    id=$(submit "${stage}_$p" "$time" "$CPUS" "$dep" work "$stage" "$p" "$N_JOBS")
    ids="$ids:$id"
  done
  echo "$ids"
}
SEL=$("$PY" -c "from trajconcept.config import selection_path; import os; print(selection_path(os.environ.get('TRAJ_PRESET', 'full')))")
DEP=""
if [ ! -f "$SEL" ]; then
  P1=$(submit prep_dev "$TIME_PREP" 4 "" prepare dev)
  W1=$(workers dev "$TIME_DEV" "afterok:$P1")
  S1=$(submit select 0-01:00:00 2 "afterany$W1" select)
  DEP="afterok:$S1"
  echo "development stage: prepare $P1, workers ${W1#:}, select $S1"
fi
P2=$(submit prep_final "$TIME_PREP" 4 "$DEP" prepare final)
W2=$(workers final "$TIME_FINAL" "afterok:$P2")
R2=$(submit report 0-04:00:00 4 "afterany$W2" report)
echo "final stage: prepare $P2, workers ${W2#:}, report $R2"
echo "follow with: squeue -u $ME   and   bash run.sh status"
