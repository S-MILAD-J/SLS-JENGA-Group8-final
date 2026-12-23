#!/bin/bash
set -o pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$REPO/setup/env.sh" ] || { echo "FATAL: $REPO is not the repository root. Submit with slurm/sub.sh." >&2; exit 2; }
source "$REPO/setup/env.sh"
cd "$REPO" || exit 2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PY=python
OOM_EXIT_CODE=86
JOBTAG="${SLURM_JOB_ID:-local}"

banner() { echo "==== $(date -u +%FT%TZ) $* ===="; }
gpu_info() { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; }

preflight() { $PY scripts/preflight.py "$@" || { echo "FATAL: preflight failed, nothing was run" >&2; exit 4; }; }

OUTCOMES="$LOG_ROOT/outcomes_${JOBTAG}_$$.tsv"
: > "$OUTCOMES"
FAILS=0; OOMS=0; OKS=0
run_or_continue() {
  banner "RUN: $*"
  "$@"; local rc=$? kind
  if [ $rc -eq 0 ]; then kind=ok; OKS=$((OKS+1))
  elif [ $rc -eq $OOM_EXIT_CODE ] && [ "${OOM_OK:-0}" = 1 ]; then kind=oom; OOMS=$((OOMS+1))
  elif [ $rc -eq $OOM_EXIT_CODE ]; then kind=OOM-FAIL; FAILS=$((FAILS+1))
  else kind=FAILED; FAILS=$((FAILS+1)); fi
  printf '%s\t%s\t%s\n' "$kind" "$rc" "$*" >> "$OUTCOMES"
  [ $kind = ok ] || echo "!!!! $kind (exit $rc); continuing. Details: the run directory's status.json"
  return 0
}
record_failure() { echo "!!!! FAILED: $*" >&2; printf 'FAILED\t-\t%s\n' "$*" >> "$OUTCOMES"; FAILS=$((FAILS+1)); }
finish() {
  banner "job summary: ok=$OKS expected-oom=$OOMS failed=$FAILS  (table: $OUTCOMES)"
  cat "$OUTCOMES"
  if [ $((OKS+OOMS+FAILS)) -eq 0 ]; then echo "FATAL: nothing was run" >&2; exit 5; fi
  [ "$FAILS" -eq 0 ] || exit 1
  exit 0
}
