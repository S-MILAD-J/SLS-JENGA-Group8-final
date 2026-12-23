#!/bin/bash
#SBATCH --job-name=s2-ppl-pg19
#SBATCH --time=06:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
LENGTHS="${LENGTHS:-8192}"
if [ "${FULL:-0}" = 1 ]; then DATA=(--data "$AUTHORS_DATASET_DIR/PPL/test_pg19.bin" --raw_bin); STAGE=s2_ppl_released_pg19_full
else DATA=(--data "$DATA_ROOT/pg19/llama2/pg19_test_first2000000.json"); STAGE=s2_ppl_released_pg19; fi
gpu_info
preflight --gpu
for L in $LENGTHS; do K=$((L/1024))k
  for m in lora jenga; do
    run_or_continue $PY scripts/eval_ppl.py --stage $STAGE --name released-$m-$K --base_model "$LLAMA2_PATH" \
       --adapter "$RELEASED_ADAPTERS/$K/$m" --adapter_origin released "${DATA[@]}" --seq_len $L
  done
  [ "${BASE:-1}" = 1 ] && run_or_continue $PY scripts/eval_ppl.py --stage $STAGE --name base-no-adapter \
       --base_model "$LLAMA2_PATH" --no_adapter --adapter_origin none "${DATA[@]}" --seq_len $L
done
finish
