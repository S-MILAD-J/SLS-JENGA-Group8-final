#!/bin/bash
#SBATCH --job-name=s5-diag-mlp
#SBATCH --time=04:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
CONFIGS="${CONFIGS:-fixed adaptive}"; SEED="${SEED:-42}"; SEQ="${SEQ:-8192}"
TRAIN="$DATA_ROOT/pubmed/llama2/pubmed_train_ft_L$SEQ.json"; TEST="$DATA_ROOT/pubmed/llama2/pubmed_test_ppl_2M.json"
[ -f "$TRAIN" ] && [ -f "$TEST" ] || { echo "FATAL: PubMed artefacts missing" >&2; exit 2; }
gpu_info
preflight --gpu
for pol in $CONFIGS; do
  case $pol in fixed) EXTRA=(--sparse 0.4);; adaptive) EXTRA=(--coverage 0.9 --min_frac 0.2 --max_frac 0.8);;
    *) record_failure "unknown policy $pol"; continue;; esac
  run_or_continue $PY scripts/finetune.py --stage s5_diag_densemlp --model_path "$LLAMA2_PATH" \
     --predictor_dir "$PREDICTOR_DIR" --train_data "$TRAIN" --method jenga --policy $pol "${EXTRA[@]}" \
     --jenga_mlp_mode time-script --seq_len "$SEQ" --steps 400 --seed "$SEED"
  if R=$($PY scripts/list_runs.py s5_diag_densemlp --completed --slurm_job "$JOBTAG" \
           --name "jenga-$pol-L$SEQ-seed$SEED" --expect_one); then
    run_or_continue $PY scripts/eval_ppl.py --stage s5_diag_densemlp_ppl --name "ft-jenga-$pol-densemlp-seed$SEED" \
       --base_model "$LLAMA2_PATH" --adapter "$RUNS_ROOT/$R/adapter" --adapter_origin finetuned \
       --adapter_run "$RUNS_ROOT/$R" --data "$TEST" --seq_len "$SEQ"
  else
    record_failure "no unique completed dense-MLP $pol fine-tuning run in job $JOBTAG"
  fi
done
finish
