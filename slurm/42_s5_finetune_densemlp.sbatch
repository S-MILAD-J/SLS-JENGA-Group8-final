#!/bin/bash
#SBATCH --job-name=s5-ft-densemlp
#SBATCH --time=12:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
CONFIG="${CONFIG:?lora|jenga-fixed|jenga-adaptive|jenga-matched}"; SEED="${SEED:-42}"; SEQ="${SEQ:-8192}"
if [ "$CONFIG" = jenga-matched ] && [ -z "${CALIB_RUN:-}" ]; then
  [ -n "${CALIB_JOB:-}" ] || { echo "FATAL: jenga-matched needs CALIB_RUN or CALIB_JOB" >&2; exit 2; }
  C=$($PY scripts/list_runs.py s5_calibration --completed --slurm_job "$CALIB_JOB" \
        --name "adaptive-cov0.9-L$SEQ" --expect_one) \
    || { echo "FATAL: no unique completed calibration run (L$SEQ) of job $CALIB_JOB" >&2; exit 2; }
  CALIB_RUN="$RUNS_ROOT/$C"; echo "calibration run: $CALIB_RUN"
fi
ARGS=(--stage s5_finetune_pubmed_densemlp --jenga_mlp_mode time-script --model_path "$LLAMA2_PATH" --predictor_dir "$PREDICTOR_DIR" --seq_len "$SEQ" --seed "$SEED"
      --steps "${STEPS:-400}" --train_data "$DATA_ROOT/pubmed/llama2/pubmed_train_ft_L$SEQ.json")
[ "$SEQ" != 8192 ] && ARGS+=(--fallback_note "seq_len $SEQ used for all configurations because dense LoRA did not fit at 8192 (see smoke run)")
case $CONFIG in
  lora)           ARGS+=(--method lora);;
  jenga-fixed)    ARGS+=(--method jenga --policy fixed --sparse 0.4);;
  jenga-adaptive) ARGS+=(--method jenga --policy adaptive --coverage 0.9 --min_frac 0.2 --max_frac 0.8);;
  jenga-matched)  ARGS+=(--method jenga --policy fixed --sparse_from_calibration "$CALIB_RUN");;
  *) echo "FATAL: unknown CONFIG $CONFIG" >&2; exit 2;;
esac
gpu_info
preflight --gpu
$PY scripts/finetune.py "${ARGS[@]}"; rc=$?
[ $rc -eq $OOM_EXIT_CODE ] && echo "OUT OF MEMORY at seq_len $SEQ: see CLUSTER_RUN_GUIDE.md (4096 fallback for ALL configs)" >&2
exit $rc
