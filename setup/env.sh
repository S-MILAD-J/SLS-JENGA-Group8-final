#!/bin/bash
jrepro_die() { echo "FATAL[env]: $*" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${JREPRO_ENV_FILE:-$REPO/configs/cluster.env}"
[ -f "$ENV_FILE" ] || jrepro_die "$ENV_FILE not found (cp configs/cluster.env.example configs/cluster.env and edit it)"
source "$ENV_FILE" || jrepro_die "could not source $ENV_FILE"
for v in WORK_ROOT RUNS_ROOT DATA_ROOT RESULTS_ROOT LOG_ROOT JENGA_AE_DIR VENV_DIR PYTHON_MODULE CUDA_MODULE; do
  [ -n "${!v:-}" ] || jrepro_die "$v is empty in $ENV_FILE"
done
case "$WORK_ROOT" in /path/to/*) jrepro_die "WORK_ROOT is still the placeholder in $ENV_FILE";; esac

if [ "${JREPRO_NO_MODULES:-0}" != 1 ]; then
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      [ -f "$f" ] && source "$f" && break
    done
  fi
  type module >/dev/null 2>&1 || jrepro_die "the 'module' command is not available on $(hostname)"
  module purge >/dev/null 2>&1 || true
  module load "$PYTHON_MODULE" || jrepro_die "module load $PYTHON_MODULE failed (check: module avail Python)"
  if [ "${JREPRO_LOAD_CUDA:-1}" = 1 ]; then
    module load "$CUDA_MODULE" || jrepro_die "module load $CUDA_MODULE failed (check: module avail CUDA)"
  fi
fi
if [ "${JREPRO_NO_VENV:-0}" != 1 ]; then
  [ -f "$VENV_DIR/bin/activate" ] || jrepro_die "virtual environment $VENV_DIR not found (run setup/01_create_env.sh)"
  source "$VENV_DIR/bin/activate" || jrepro_die "could not activate $VENV_DIR"
  python -c 'import sys' >/dev/null 2>&1 || jrepro_die "the venv's python does not start (wrong PYTHON_MODULE?)"
  VENV_PY=$(sed -n 's/^version *= *\([0-9]*\.[0-9]*\).*/\1/p' "$VENV_DIR/pyvenv.cfg" 2>/dev/null)
  CUR_PY=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  [ -z "$VENV_PY" ] || [ "$VENV_PY" = "$CUR_PY" ] || \
    jrepro_die "venv was built with Python $VENV_PY but python is $CUR_PY (PYTHON_MODULE changed?)"
fi
mkdir -p "$RUNS_ROOT" "$DATA_ROOT" "$RESULTS_ROOT" "$RESULTS_ROOT/selections" "$LOG_ROOT" "$REPO/selections" \
  || jrepro_die "cannot create the output directories below $WORK_ROOT"
for d in "$RUNS_ROOT" "$DATA_ROOT" "$RESULTS_ROOT" "$LOG_ROOT"; do
  [ -w "$d" ] || jrepro_die "$d is not writable"
done
export REPO RUNS_ROOT DATA_ROOT RESULTS_ROOT LOG_ROOT JENGA_AE_DIR CKPT_DIR AUTHORS_DATASET_DIR
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
