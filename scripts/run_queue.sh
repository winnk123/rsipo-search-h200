#!/usr/bin/env bash
# Sequential unattended training queue for H200 (Search-QA 3B).
# Usage:
#   bash scripts/run_queue.sh search_pure_grpo search_early_stop_60 search_seed search_rsipo
set -euo pipefail

if (( $# == 0 )); then
  echo "Usage: bash scripts/run_queue.sh <exp1> [exp2 ...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
QUEUE_LOG="$WORKSPACE/logs/queue_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORKSPACE/logs"

echo "=== Starting queue ($*) at $(date) ===" | tee -a "$QUEUE_LOG"
for exp in "$@"; do
  echo ">>> [$(date)] Launching $exp" | tee -a "$QUEUE_LOG"
  if WORKSPACE="$WORKSPACE" bash "$WORKSPACE/scripts/run_exp.sh" "$exp"; then
    echo ">>> [$(date)] FINISHED $exp (rc=0)" | tee -a "$QUEUE_LOG"
  else
    rc=$?
    echo ">>> [$(date)] FAILED $exp (rc=$rc) — continuing to next experiment" | tee -a "$QUEUE_LOG"
  fi
done
echo "=== Queue complete at $(date) ===" | tee -a "$QUEUE_LOG"
