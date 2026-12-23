#!/bin/bash
#SBATCH --job-name=jenga-ppl-llama2
#SBATCH --partition=gpu   # find it with: sinfo -o "%P %D %c %m %G %l"
#SBATCH --gres=gpu:1                          # one L40 (48 GB) is enough for everything here
#SBATCH --cpus-per-task=10                    # Blythe rule of thumb: ~10 CPU cores per GPU
#SBATCH --mem=60G                             # Blythe rule of thumb: ~60 GB RAM per GPU
#SBATCH --time=03:00:00                       # hh:mm:ss  (4 lengths x 2 adapters, with margin)
#SBATCH --output=blythe/slurm_logs/%x_%j.log  # Slurm log: blythe/slurm_logs/<job-name>_<job-id>.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
LENGTHS=${@:-"8"}

for L in $LENGTHS; do
  SEQ=$((L * 1024))
  for method in lora jenga; do
    ADAPTER=checkpoints/peft_model/rp/${L}k/$method
    [ -e "$ADAPTER" ] || ADAPTER=checkpoints/peft_model/rp/8k/$method
    if [ "$L" = 8 ]; then LOG=logs/end2end/accuracy/ppl-${method}-pg-8k-${GPU_TAG}-subset.log
    else LOG=logs/end2end/accuracy/ppl-${method}-pg-${L}k-${GPU_TAG}-subset.log; fi
    echo "[$(date +%T)] PPL Llama-2 ${L}K (seq_len $SEQ)  adapter=$ADAPTER  -> $LOG"
    python src/experiment/end2end/accuracy/ppl.py --seq_len $SEQ \
        --peft_model $ADAPTER \
        --data_path blythe/data/test_pg19_2M.bin \
        > $LOG 2>&1 || echo "  FAILED (see $LOG; OOM at long lengths is possible)"
    echo "adapter_used=$ADAPTER" >> $LOG
  done
done

python blythe/tools/summarize.py ppl-llama | tee blythe/results/ppl_llama2_summary.txt
