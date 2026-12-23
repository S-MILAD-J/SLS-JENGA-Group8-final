#!/bin/bash
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
ENV_FILE="${JREPRO_ENV_FILE:-configs/cluster.env}"
[ -f "$ENV_FILE" ] || { echo "FATAL: $ENV_FILE not found" >&2; exit 2; }
source "$ENV_FILE"
JOB="${1:?usage: sub.sh JOB.sbatch [VAR=value ...] [-- sbatch options]}"; shift
[ -f "slurm/$JOB" ] || { echo "FATAL: slurm/$JOB not found" >&2; exit 2; }
EXPORTS="ALL"; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --) shift; EXTRA=("$@"); break;;
    *=*) case "$1" in *,*) echo "FATAL: commas are not allowed in exported values ($1); use ':'" >&2; exit 2;; esac
         EXPORTS="$EXPORTS,$1";;
    *) echo "FATAL: bad argument $1" >&2; exit 2;;
  esac
  shift
done
[ -n "${LOG_ROOT:-}" ] || { echo "FATAL: LOG_ROOT empty" >&2; exit 2; }
mkdir -p "$LOG_ROOT"
case "$JOB" in
  *cpu*) PART="${SLURM_CPU_PARTITION:?}"; GRES=(); MEM="${SLURM_CPU_MEM:-64G}"; CPUS="${SLURM_CPU_CPUS:-16}";;
  *)     PART="${SLURM_GPU_PARTITION:?}"; GRES=(--gres="${SLURM_GPU_GRES:?}"); MEM="${SLURM_GPU_MEM:-60G}"; CPUS="${SLURM_GPU_CPUS:-10}";;
esac
ACC=(); [ -n "${SLURM_ACCOUNT:-}" ] && ACC=(--account="$SLURM_ACCOUNT")
ID=$(sbatch --parsable --partition="$PART" "${GRES[@]}" "${ACC[@]}" --mem="$MEM" --cpus-per-task="$CPUS" \
  --output="$LOG_ROOT/%x-%j.out" --export="$EXPORTS" "${EXTRA[@]}" "slurm/$JOB")
ID="${ID%%;*}"
[[ "$ID" =~ ^[0-9]+$ ]] || { echo "FATAL: sbatch returned '$ID'" >&2; exit 3; }
echo "$ID"
