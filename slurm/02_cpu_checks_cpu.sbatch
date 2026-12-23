#!/bin/bash
#SBATCH --job-name=cpu-checks
#SBATCH --time=00:45:00
set -o pipefail
bash "$SLURM_SUBMIT_DIR/setup/03_cpu_checks.sh"
