#!/bin/bash
set -eo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$BUNDLE_DIR/config.sh"

echo "== 1. Load the Python module: $PYTHON_MODULE"
module purge
module load "$PYTHON_MODULE"
python --version
PYV=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ "$PYV" != "3.10" && "$PYV" != "3.11" ]]; then
  echo "!! Python $PYV found. torch 2.1.2 needs Python 3.10 or 3.11."
  echo "!! Pick another module (module avail Python) and edit PYTHON_MODULE in config.sh."
  exit 1
fi

echo "== 2. Clone the Jenga repository into $REPO_DIR"
mkdir -p "$(dirname "$REPO_DIR")"
if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone https://github.com/Pairshoe/Jenga-AE "$REPO_DIR"
else
  echo "   (already cloned, skipping)"
fi

echo "== 3. Copy these helper files into the repo as $REPO_DIR/blythe"
if [[ "$BUNDLE_DIR" != "$REPO_DIR/blythe" ]]; then
  mkdir -p "$REPO_DIR/blythe"
  cp -r "$BUNDLE_DIR"/. "$REPO_DIR/blythe/"
fi
mkdir -p "$REPO_DIR/blythe/slurm_logs" "$REPO_DIR/blythe/results" "$REPO_DIR/blythe/data"

echo "== 4. Create the virtual environment $VENV_DIR"
if [[ ! -d "$VENV_DIR" ]]; then
  python -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade "pip<25" wheel "setuptools<70" packaging ninja psutil

echo "== 5. Install PyTorch 2.1.2 (CUDA 12.1 build, works on L40 GPUs)"
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121

echo "== 6. Install the other pinned packages"
pip install -r "$REPO_DIR/blythe/requirements-blythe.txt"

echo "== 7. DeepSpeed (listed by the repo; not needed by our jobs, so a failure here is OK)"
pip install deepspeed==0.14.0 || echo "   DeepSpeed failed to install -- fine, our jobs do not use it."

echo "== 8. FlashAttention 2 (downloads a ready-made wheel; no compiling if all goes well)"
CPTAG="cp${PYV/./}"
FA_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.1cxx11abiFALSE-${CPTAG}-${CPTAG}-linux_x86_64.whl"
pip install "$FA_WHEEL" || {
  echo "   Prebuilt wheel failed; trying the source package with the CUDA module loaded."
  module load CUDA/12.1.1 && pip install flash-attn==2.6.3 --no-build-isolation
} || {
  echo "!! flash-attn install failed. See the 'If flash-attn fails' section of the guide."
  exit 1
}

echo "== 9. Install the Jenga code itself (editable mode)"
cd "$REPO_DIR"
pip install -e .

echo "== 10. Quick import check (CPU only, no GPU on the login node)"
python - <<'PY'
import torch, transformers, peft, datasets, flash_attn, jenga
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("transformers", transformers.__version__, "| peft", peft.__version__, "| datasets", datasets.__version__)
print("flash_attn", flash_attn.__version__)
print("jenga package found at", jenga.__path__[0])
PY

echo
echo "Setup finished. Next: bash $REPO_DIR/blythe/01_download.sh"
