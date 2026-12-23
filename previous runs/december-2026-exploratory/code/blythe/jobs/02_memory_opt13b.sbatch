#!/bin/bash
#SBATCH --job-name=jenga-mem-opt
#SBATCH --partition=gpu   # find it with: sinfo -o "%P %D %c %m %G %l"
#SBATCH --gres=gpu:1                          # one L40 (48 GB) is enough for everything here
#SBATCH --cpus-per-task=10                    # Blythe rule of thumb: ~10 CPU cores per GPU
#SBATCH --mem=60G                             # Blythe rule of thumb: ~60 GB RAM per GPU
#SBATCH --time=01:00:00                         # hh:mm:ss  (estimate x2 for safety)
#SBATCH --output=blythe/slurm_logs/%x_%j.log  # Slurm log: blythe/slurm_logs/<job-name>_<job-id>.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"


for len in 4096 8192; do
  for method in base llora jenga; do
    run_mem $method opt-1.3b $len
  done
done

python blythe/tools/summarize.py memory | tee blythe/results/memory_after_opt_job.txt
