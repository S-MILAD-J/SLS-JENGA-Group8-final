#!/bin/bash
#SBATCH --job-name=novelty-cov
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
python blythe/tools/eval_predictor.py --predictor_path checkpoints/predictor --name authors-predictor \
    --seq_len 4096 --n_samples 16
python blythe/tools/summarize.py novelty-coverage | tee blythe/results/novelty_coverage_summary.txt
