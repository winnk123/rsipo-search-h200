#!/usr/bin/env bash
# Isolated sequential training queue for GT-JSD Search-QA experiments on H200.
# Writes all outputs exclusively under $WORKSPACE/logs_gt_jsd/ (never touches $WORKSPACE/logs/).
#
# Usage:
#   bash scripts/run_gt_jsd_queue.sh search_gt_jsd_all_turn search_gt_jsd_answer_only
#   STEPS=150 SAVE_FREQ=30 bash scripts/run_gt_jsd_queue.sh search_gt_jsd_all_turn search_gt_jsd_answer_only
set -euo pipefail

if (( $# == 0 )); then
  echo "Usage: bash scripts/run_gt_jsd_queue.sh <exp1> [exp2 ...]" >&2
  echo "Supported: search_gt_jsd_all_turn search_gt_jsd_answer_only search_gt_jsd_answer_dochit" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ISOLATED_ROOT="${GT_JSD_LOG_ROOT:-$WORKSPACE/logs_gt_jsd}"
QUEUE_LOG="$ISOLATED_ROOT/queue_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$ISOLATED_ROOT"

echo "=== Starting isolated GT-JSD queue ($*) at $(date) ===" | tee -a "$QUEUE_LOG"
for exp in "$@"; do
  echo ">>> [$(date)] Launching $exp" | tee -a "$QUEUE_LOG"
  if WORKSPACE="$WORKSPACE" bash "$WORKSPACE/scripts/run_gt_jsd_exp.sh" "$exp"; then
    echo ">>> [$(date)] FINISHED $exp (rc=0)" | tee -a "$QUEUE_LOG"
  else
    rc=$?
    echo ">>> [$(date)] FAILED $exp (rc=$rc) — continuing to next experiment" | tee -a "$QUEUE_LOG"
  fi
done
echo "=== Isolated GT-JSD queue complete at $(date) ===" | tee -a "$QUEUE_LOG"
