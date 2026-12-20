#!/usr/bin/env bash
# Idempotent environment setup for CoDe-OPD Stage A (WebShop + 8x H200 / A100 / A6000).
#
# Usage:
#   # Option A (fresh conda env named 'cord', Python 3.12):
#   bash scripts/setup_env_h200.sh
#
#   # Option B (install into the currently activated Python/venv without creating conda env):
#   SKIP_CONDA=1 bash scripts/setup_env_h200.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

ENV_NAME="${ENV_NAME:-cord}"
SKIP_CONDA="${SKIP_CONDA:-0}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-1}"
SPACY_WHL="${SPACY_WHL:-https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl}"

echo "=== CoDe-OPD Environment Setup ==="
if [[ "${SKIP_CONDA}" != "1" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found. Install Miniconda/Anaconda or activate a Python 3.12 venv and rerun with SKIP_CONDA=1." >&2
    exit 1
  fi
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[1/5] Creating conda env '${ENV_NAME}' (python=3.12)..."
    conda create -n "${ENV_NAME}" python=3.12 -y
  else
    echo "[1/5] Reusing existing conda env '${ENV_NAME}'."
  fi
  conda activate "${ENV_NAME}"

  if ! command -v java >/dev/null 2>&1; then
    echo "[2/5] Installing OpenJDK 11 into conda env '${ENV_NAME}'..."
    conda install -c conda-forge openjdk=11 -y
  else
    echo "[2/5] Java already installed: $(command -v java)"
  fi
  if [[ -z "${JAVA_HOME:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
    export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
  fi
else
  echo "[1/5] SKIP_CONDA=1: using active Python $(command -v python)"
  if ! command -v java >/dev/null 2>&1; then
    echo "ERROR: 'java' not found on PATH. Install OpenJDK >= 11 (e.g. apt-get install -y openjdk-11-jdk) and rerun." >&2
    exit 1
  fi
fi

echo "[3/5] Installing Python dependencies (requirements-webshop.txt + modelscope)..."
pip install -r requirements-webshop.txt
pip install modelscope

if [[ "${INSTALL_FLASH_ATTN}" == "1" ]]; then
  if python -c "import flash_attn" >/dev/null 2>&1; then
    echo "[4/5] flash_attn already installed."
  else
    echo "[4/5] Installing flash-attn==2.8.3 (--no-build-isolation)..."
    pip install flash-attn==2.8.3 --no-build-isolation
  fi
fi

echo "[5/5] Installing editable package and spaCy en_core_web_sm..."
pip install -e . --no-deps
if ! python -c "import spacy; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
  pip install --no-deps "${SPACY_WHL}" || python -m spacy download en_core_web_sm
fi

echo ""
echo "=== Verifying all required runtime imports ==="
python - << 'EOF'
import importlib, shutil, subprocess, sys
for mod in ("torch", "vllm", "transformers", "flash_attn", "ray", "pyserini", "spacy", "modelscope"):
    m = importlib.import_module(mod)
    print(f"  [OK] {mod}: {getattr(m, '__version__', 'installed')}")
import spacy
spacy.load("en_core_web_sm")
print("  [OK] spacy model: en_core_web_sm")
assert shutil.which("java"), "java missing from PATH"
ver = subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT, text=True).splitlines()[0]
print(f"  [OK] java: {ver}")
EOF

echo ""
echo "=== [ENV OK] Ready to run: bash scripts/run_stage_a_h200.sh ==="
