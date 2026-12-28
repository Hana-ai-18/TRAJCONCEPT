#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SEL=$("$PY" -c "from trajconcept.config import selection_path; import os; print(selection_path(os.environ.get('TRAJ_PRESET', 'full')))")
if [ ! -f "$SEL" ]; then
  bash scripts/job.sh prepare dev
  bash scripts/job.sh work dev 0 1
  bash scripts/job.sh select
fi
bash scripts/job.sh prepare final
bash scripts/job.sh work final 0 1
bash scripts/job.sh report
