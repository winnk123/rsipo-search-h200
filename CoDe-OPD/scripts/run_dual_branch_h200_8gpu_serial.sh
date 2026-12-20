#!/usr/bin/env bash
# ==============================================================================
# Option 1: 8x H200 Serial Launcher for Core Dual-Branch Ablation
#   E03 (skillsd_base) -> E04 (skillsd_proj_opsd)
#   -> E05 (skillsd_proj_grpo) -> E10 (skillsd_opsd_norm_match)
#
# Estimated wall time on 8x H200 (141GB NVLink):
#   WebShop (150 steps, TP=2): ~5.5h/arm x 4 = ~21-22h total
#   ALFWorld (150 steps, TP=2): ~6.5-8h/arm x 4 = ~26-32h total
# ==============================================================================
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

export TASK="${TASK:-webshop}"
export MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export ARMS="${ARMS:-skillsd_base skillsd_proj_opsd skillsd_proj_grpo skillsd_opsd_norm_match}"
export GPUS="${GPUS:-8}"
export TP="${TP:-2}"
export MICRO_BS="${MICRO_BS:-4}"
export LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-4}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.6}"
export SEED="${SEED:-0}"
export STEPS="${STEPS:-150}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export PROJECT_NAME="${PROJECT_NAME:-code-opd-dual-branch}"
export OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/h200_dual_branch_8gpu_serial_${TASK}_s${SEED}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

echo "============================================================"
echo " [Option 1] 8x H200 Serial — Dual-Branch Core Ablation"
echo "============================================================"
echo "ARMS     : ${ARMS}"
echo "TASK     : ${TASK} | STEPS=${STEPS} | SEED=${SEED}"
echo "GPUS/TP  : ${GPUS} / ${TP} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "OUT_ROOT : ${OUT_ROOT}"
echo "============================================================"

exec bash "${REPO_ROOT}/scripts/run_stage_a_h200.sh"
