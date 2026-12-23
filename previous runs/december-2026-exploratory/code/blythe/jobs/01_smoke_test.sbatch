#!/bin/bash
#SBATCH --job-name=jenga-smoke
#SBATCH --partition=gpu   # find it with: sinfo -o "%P %D %c %m %G %l"
#SBATCH --gres=gpu:1                          # one L40 (48 GB) is enough for everything here
#SBATCH --cpus-per-task=10                    # Blythe rule of thumb: ~10 CPU cores per GPU
#SBATCH --mem=60G                             # Blythe rule of thumb: ~60 GB RAM per GPU
#SBATCH --time=00:30:00                         # hh:mm:ss  (estimate x2 for safety)
#SBATCH --output=blythe/slurm_logs/%x_%j.log  # Slurm log: blythe/slurm_logs/<job-name>_<job-id>.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"


python - <<'PY'
import torch, flash_attn
from flash_attn import flash_attn_func
q = torch.randn(1, 4096, 16, 64, device="cuda", dtype=torch.bfloat16)
out = flash_attn_func(q, q, q, causal=True)
print("FlashAttention", flash_attn.__version__, "works on", torch.cuda.get_device_name(0), "->", tuple(out.shape))
PY

run_mem jenga opt-1.3b 4096
echo "--- last lines of the experiment log:"
tail -n 3 "logs/end2end/memory/opt-1.3b-4096-${GPU_TAG}.log"
echo "If you see 'reserve: ...' lines above, everything works. Go on to job 02."
