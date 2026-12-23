#!/bin/bash
#SBATCH --job-name=jenga-steptime
#SBATCH --partition=gpu   # find it with: sinfo -o "%P %D %c %m %G %l"
#SBATCH --gres=gpu:1                          # one L40 (48 GB) is enough for everything here
#SBATCH --cpus-per-task=10                    # Blythe rule of thumb: ~10 CPU cores per GPU
#SBATCH --mem=60G                             # Blythe rule of thumb: ~60 GB RAM per GPU
#SBATCH --time=02:30:00                         # hh:mm:ss  (estimate x2 for safety)
#SBATCH --output=blythe/slurm_logs/%x_%j.log  # Slurm log: blythe/slurm_logs/<job-name>_<job-id>.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"


for rep in 1 2 3; do
  for model in opt-1.3b llama2; do
    for method in base llora jenga; do
      run_time $method $model 4096 "${GPU_TAG}r${rep}"
    done
  done
done

python blythe/tools/summarize.py time | tee blythe/results/time_summary.txt
