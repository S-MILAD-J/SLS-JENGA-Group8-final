#!/bin/bash
#SBATCH --job-name=s4-ppl-xdomain
#SBATCH --time=04:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
LENGTHS="${LENGTHS:-8192}"
DATA="$DATA_ROOT/pubmed/llama2/pubmed_test_ppl_2M.json"
gpu_info
preflight --gpu
for L in $LENGTHS; do K=$((L/1024))k
  for m in lora jenga; do
    run_or_continue $PY scripts/eval_ppl.py --stage s4_ppl_released_pubmed --name xdomain-released-$m-$K \
       --base_model "$LLAMA2_PATH" --adapter "$RELEASED_ADAPTERS/$K/$m" --adapter_origin released --data "$DATA" --seq_len $L
  done
  [ "${BASE:-1}" = 1 ] && run_or_continue $PY scripts/eval_ppl.py --stage s4_ppl_released_pubmed --name base-no-adapter \
       --base_model "$LLAMA2_PATH" --no_adapter --adapter_origin none --data "$DATA" --seq_len $L
done
finish
