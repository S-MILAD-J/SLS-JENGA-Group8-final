#!/bin/bash
#SBATCH --job-name=s2-verbatim
#SBATCH --time=08:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
unset PYTORCH_CUDA_ALLOC_CONF
preflight --gpu
export OOM_OK=1
PURPOSE="${PURPOSE:?memory|time}"; FAMILY="${FAMILY:?llama|opt}"
case "$PURPOSE/$FAMILY" in memory/llama|memory/opt|time/llama|time/opt) ;; *) echo "FATAL: bad PURPOSE/FAMILY" >&2; exit 2;; esac
LENGTHS="${LENGTHS:-4096 8192}"; TRIALS="${TRIALS:-3}"
case $FAMILY in llama) MODEL=llama2;; opt) MODEL=opt-1.3b;; esac
gpu_info
for L in $LENGTHS; do
  ORDER=$($PY - "$TRIALS" <<'PY'
import itertools, random, sys
n = int(sys.argv[1]); perms = list(itertools.permutations(["base", "llora", "jenga"])); rng = random.Random(7); out = []
while len(out) < n:
    b = perms[:]; rng.shuffle(b); out += b
print(";".join(",".join(p) for p in out[:n]))
PY
) || { echo "FATAL: could not plan the method order" >&2; exit 3; }
  [ -n "$ORDER" ] || { echo "FATAL: empty plan" >&2; exit 3; }
  t=0
  IFS=';' read -ra PERMS <<< "$ORDER"
  for perm in "${PERMS[@]}"; do
    for m in ${perm//,/ }; do
      run_or_continue $PY scripts/run_upstream_verbatim.py --purpose "$PURPOSE" --family "$FAMILY" --model "$MODEL" \
         --method "$m" --seq_len "$L" --trial $t --device_tag "$GPU_TAG"
    done; t=$((t+1))
  done
done
finish
