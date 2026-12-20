#!/usr/bin/env bash
# Option 1: 8x H200 Serial Launcher (E03 -> E04 -> E05 -> E10, WebShop 150 steps, ~21-22h)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_ROOT}/CoDe-OPD/scripts/run_dual_branch_h200_8gpu_serial.sh" "$@"
