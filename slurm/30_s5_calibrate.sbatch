#!/bin/bash
#SBATCH --job-name=s5-calibrate
#SBATCH --time=02:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
SEQ="${SEQ:-8192}"
gpu_info
preflight --gpu
run_or_continue $PY scripts/calibrate_retention.py --stage s5_calibration --model_path "$LLAMA2_PATH" \
   --predictor_dir "$PREDICTOR_DIR" --data "$DATA_ROOT/pubmed/llama2/pubmed_val_calib_L$SEQ.json" \
   --seq_len "$SEQ" --n_chunks 64 --coverage 0.9 --min_frac 0.2 --max_frac 0.8
finish
