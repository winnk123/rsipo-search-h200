#!/usr/bin/env bash
# ==============================================================================
# Option 2: 2x4-GPU Parallel Launcher on a Single 8x H200 Node
#   Slot A (GPUs 0,1,2,3): E03 (skillsd_base)      -> E05 (skillsd_proj_grpo)
#   Slot B (GPUs 4,5,6,7): E04 (skillsd_proj_opsd) -> E10 (skillsd_opsd_norm_match)
#
# Wave 1 (~7-8h): E03 & E04 complete simultaneously (baseline vs method).
# Wave 2 (~7-8h): E05 & E10 complete simultaneously (mechanistic controls).
# Estimated wall time on 8x H200: ~14-16h total (WebShop, 150 steps).
#
# Isolation guarantees:
#   - Single-process preflight (disk, deps, WebShop Lucene index, pytest) runs
#     ONCE before spawning Slot A and Slot B.
#   - Distinct CUDA_VISIBLE_DEVICES, RAY_TMPDIR (short path < 30 chars), and
#     MASTER_PORT per slot.
#   - Atomic flock around bundle archiving and ModelScope uploads.
# ==============================================================================
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

export TASK="${TASK:-webshop}"
export MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export SLOT_A_ARMS="${SLOT_A_ARMS:-skillsd_base skillsd_proj_grpo}"
export SLOT_B_ARMS="${SLOT_B_ARMS:-skillsd_proj_opsd skillsd_opsd_norm_match}"
export TP="${TP:-2}"
export MICRO_BS="${MICRO_BS:-4}"
export LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-4}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.6}"
export SEED="${SEED:-0}"
export STEPS="${STEPS:-150}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export SKIP_EVAL="${SKIP_EVAL:-0}"
export EXPORT_HF="${EXPORT_HF:-1}"
export EXPORT_STEPS="${EXPORT_STEPS:-60 150}"
export AUTO_SETUP_WEBSHOP="${AUTO_SETUP_WEBSHOP:-1}"
export PROJECT_NAME="${PROJECT_NAME:-code-opd-dual-branch}"
export OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/h200_dual_branch_2x4_parallel_${TASK}_s${SEED}}"
export MODELSCOPE_REPO="${MODELSCOPE_REPO:-}"

unset NCCL_IB_DISABLE NCCL_P2P_DISABLE
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
  export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
fi
if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -z "${MODELSCOPE_REPO}" ]]; then
  echo "ERROR: MODELSCOPE_API_TOKEN is set but MODELSCOPE_REPO is empty." >&2
  exit 1
fi

echo "============================================================"
echo " [Option 2] 2x4-GPU Parallel — Dual-Branch Core Ablation"
echo "============================================================"
echo "Slot A (GPUs 0-3) : ${SLOT_A_ARMS}"
echo "Slot B (GPUs 4-7) : ${SLOT_B_ARMS}"
echo "TASK / STEPS/SEED : ${TASK} / ${STEPS} / ${SEED}"
echo "TP / MICRO_BS     : ${TP} / ${MICRO_BS}"
echo "OUT_ROOT          : ${OUT_ROOT}"
echo "============================================================"

# --- Single-process Preflight (run ONCE before spawning parallel slots) ---
echo ""
echo "[Preflight 1/4] Checking 8 GPUs, CPU count, disk space (>=415 GiB), and dependencies..."
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader
GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${GPU_COUNT}" -lt 8 ]]; then
  echo "ERROR: 2x4-GPU parallel mode requires 8 visible GPUs, found ${GPU_COUNT}." >&2
  exit 1
fi
CPU_COUNT="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 0)"
echo "Host CPU cores: ${CPU_COUNT} (recommend >= 64 cores for concurrent 2x4 WebShop environments)"

mkdir -p "${OUT_ROOT}"
FREE_GIB="$(df -BG --output=avail "${OUT_ROOT}" | tail -n 1 | tr -dc '0-9')"
REQ_GIB=415
echo "Free disk on ${OUT_ROOT}: ${FREE_GIB} GiB (required >= ${REQ_GIB} GiB for 4 arms)"
if [[ "${FREE_GIB}" -lt "${REQ_GIB}" ]]; then
  echo "ERROR: Need >= ${REQ_GIB} GiB free disk on ${OUT_ROOT}, found ${FREE_GIB} GiB." >&2
  exit 1
fi

python - << 'PYEOF'
import importlib, os, shutil, sys
req = ["torch", "vllm", "transformers", "flash_attn", "ray", "pytest"]
if os.environ.get("TASK", "webshop") == "webshop":
    req += ["pyserini", "spacy"]
if os.environ.get("MODELSCOPE_API_TOKEN", "").strip():
    req += ["modelscope"]
missing = []
for mod in req:
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({exc})")
if os.environ.get("TASK", "webshop") == "webshop":
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except Exception as exc:
        missing.append(f"en_core_web_sm ({exc})")
    if not shutil.which("java"):
        missing.append("java (not found on PATH)")
if missing:
    print("ERROR: Missing dependencies — run 'bash scripts/setup_env_h200.sh' first:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
print("All required Python/Java dependencies verified.")
PYEOF

echo ""
echo "[Preflight 2/4] Verifying ${TASK} assets once before parallel launch..."
if [[ "${TASK}" == "webshop" ]]; then
  export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
  export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
  if [[ ! -f "${WEBSHOP_DATA}/items_shuffle_1000.json" || ! -f "${WEBSHOP_DATA}/index_manifest.json" || ! -d "${WEBSHOP_INDEX}" ]]; then
    if [[ "${AUTO_SETUP_WEBSHOP}" == "1" ]]; then
      bash scripts/setup_webshop.sh --directory "${WEBSHOP_DATA}"
    else
      echo "ERROR: Missing WEBSHOP_DATA=${WEBSHOP_DATA} or WEBSHOP_INDEX=${WEBSHOP_INDEX}." >&2
      exit 1
    fi
  fi
elif [[ "${TASK}" == "alfworld" ]]; then
  export ALFWORLD_DATA="${ALFWORLD_DATA:-${REPO_ROOT}/data/alfworld}"
  if [[ ! -d "${ALFWORLD_DATA}/json_2.1.1/train" ]]; then
    echo "ERROR: Missing ALFWORLD_DATA=${ALFWORLD_DATA}." >&2
    exit 1
  fi
fi

echo ""
echo "[Preflight 3/4] Running unit tests once (CUDA GPU 0)..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python tests/test_code_projection.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python -m pytest -q tests/test_dual_branch_ablation.py

RAY_TMP_A="/tmp/ray_db_A_$$"
RAY_TMP_B="/tmp/ray_db_B_$$"
mkdir -p "${RAY_TMP_A}" "${RAY_TMP_B}"

PID_A=""
PID_B=""
cleanup() {
  local rc=$?
  if [[ -n "${PID_A}" ]] && kill -0 "${PID_A}" 2>/dev/null; then
    kill "${PID_A}" 2>/dev/null || true
  fi
  if [[ -n "${PID_B}" ]] && kill -0 "${PID_B}" 2>/dev/null; then
    kill "${PID_B}" 2>/dev/null || true
  fi
  rm -rf "${RAY_TMP_A}" "${RAY_TMP_B}" 2>/dev/null || true
  exit "${rc}"
}
trap cleanup INT TERM

echo ""
echo "[Preflight 4/4] Launching Slot A (GPUs 0-3) and Slot B (GPUs 4-7) in parallel..."
echo "  Slot A log: ${OUT_ROOT}/slot_A.log"
echo "  Slot B log: ${OUT_ROOT}/slot_B.log"

(
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  export GPUS=4
  export ARMS="${SLOT_A_ARMS}"
  export SKIP_PREFLIGHT=1
  export RAY_TMPDIR="${RAY_TMP_A}"
  export MASTER_PORT=29511
  exec bash "${REPO_ROOT}/scripts/run_stage_a_h200.sh"
) >"${OUT_ROOT}/slot_A.log" 2>&1 &
PID_A=$!

# Stagger startup by 15s to smooth peak model/index load burst
sleep 15

(
  export CUDA_VISIBLE_DEVICES=4,5,6,7
  export GPUS=4
  export ARMS="${SLOT_B_ARMS}"
  export SKIP_PREFLIGHT=1
  export RAY_TMPDIR="${RAY_TMP_B}"
  export MASTER_PORT=29611
  exec bash "${REPO_ROOT}/scripts/run_stage_a_h200.sh"
) >"${OUT_ROOT}/slot_B.log" 2>&1 &
PID_B=$!

echo "Started Slot A (PID=${PID_A}) and Slot B (PID=${PID_B}). Tail logs with:"
echo "  tail -f ${OUT_ROOT}/slot_A.log ${OUT_ROOT}/slot_B.log"

RC_A=0
RC_B=0
wait "${PID_A}" || RC_A=$?
wait "${PID_B}" || RC_B=$?

rm -rf "${RAY_TMP_A}" "${RAY_TMP_B}" 2>/dev/null || true

echo ""
echo "============================================================"
echo " 2x4-GPU Parallel Run Summary"
echo "   Slot A (${SLOT_A_ARMS}): exit=${RC_A} (log: ${OUT_ROOT}/slot_A.log)"
echo "   Slot B (${SLOT_B_ARMS}): exit=${RC_B} (log: ${OUT_ROOT}/slot_B.log)"
echo "============================================================"

if [[ "${RC_A}" -ne 0 || "${RC_B}" -ne 0 ]]; then
  exit 1
fi
