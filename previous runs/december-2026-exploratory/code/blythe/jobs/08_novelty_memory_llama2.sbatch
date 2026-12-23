#!/bin/bash
#SBATCH --job-name=novelty-mem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
export JENGA_LOG=1
BASE_TAG=$GPU_TAG
for len in 4096 8192; do
  for mode in fixed gradual linear adaptive; do
    export JENGA_MODE=$mode
    GPU_TAG="${BASE_TAG}-${mode}"
    run_mem jenga llama2 $len
  done
done
GPU_TAG=$BASE_TAG
python blythe/tools/summarize.py novelty-memory | tee blythe/results/novelty_memory_summary.txt
