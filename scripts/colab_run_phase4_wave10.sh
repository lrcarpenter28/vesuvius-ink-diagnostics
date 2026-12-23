#!/usr/bin/env bash
# Safe entry wrapper: defaults strictly to Job 1 control; refuses accidental un-gated unread execution.
set -euo pipefail

STAGE="${WAVE10_STAGE:-job1_control}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$STAGE" == "job1_control" ]]; then
  exec bash "$SCRIPT_DIR/colab_run_phase4_wave10_job1_control.sh"
elif [[ "$STAGE" == "job2_unread" ]]; then
  exec bash "$SCRIPT_DIR/colab_run_phase4_wave10_job2_unread.sh"
else
  echo "ERROR: Unsupported WAVE10_STAGE='$STAGE' (expected 'job1_control' or 'job2_unread')." >&2
  exit 2
fi
