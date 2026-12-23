#!/bin/bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JREPRO_NO_VENV=1 source "$HERE/setup/env.sh"
python -c 'import sys; assert sys.version_info[:2] in ((3,10),(3,11)), "need Python 3.10/3.11"'
[ -d "$VENV_DIR" ] || python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade "pip<25" wheel "setuptools<70" packaging ninja psutil
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r "$HERE/configs/requirements.txt"
PYV=$(python -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.1cxx11abiFALSE-${PYV}-${PYV}-linux_x86_64.whl" \
  || pip install flash-attn==2.6.3 --no-build-isolation
pip freeze > "$VENV_DIR/pip-freeze.txt"
python "$HERE/scripts/preflight.py"
echo "environment ready: $VENV_DIR (freeze in pip-freeze.txt)"
