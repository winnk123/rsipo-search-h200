#!/usr/bin/env bash
# Option 2: 2x4-GPU Parallel Launcher on a Single 8x H200 Node (~14-16h)
#   Slot A (GPUs 0-3): E03 (skillsd_base)      -> E05 (skillsd_proj_grpo)
#   Slot B (GPUs 4-7): E04 (skillsd_proj_opsd) -> E10 (skillsd_opsd_norm_match)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_ROOT}/CoDe-OPD/scripts/run_dual_branch_h200_2x4_parallel.sh" "$@"
