#!/bin/bash
#SBATCH --job-name=jenga-ft-ppl
#SBATCH --partition=gpu   # find it with: sinfo -o "%P %D %c %m %G %l"
#SBATCH --gres=gpu:1                          # one L40 (48 GB) is enough for everything here
#SBATCH --cpus-per-task=10                    # Blythe rule of thumb: ~10 CPU cores per GPU
#SBATCH --mem=60G                             # Blythe rule of thumb: ~60 GB RAM per GPU
#SBATCH --time=02:00:00                         # hh:mm:ss  (estimate x2 for safety)
#SBATCH --output=blythe/slurm_logs/%x_%j.log  # Slurm log: blythe/slurm_logs/<job-name>_<job-id>.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"


MAX_STEPS=1000
LR=${LR:-2e-5}
SEQ=4096

for method in lora jenga; do
  echo "[$(date +%T)] FINE-TUNE  method=$method  steps=$MAX_STEPS"
  python blythe/tools/finetune_opt.py \
      --method $method \
      --model_name_or_path checkpoints/opt-1.3b \
      --output_dir blythe/runs/opt-1.3b-${SEQ}-${method} \
      --model_max_length $SEQ \
      --n_train_docs 5000 \
      --max_steps $MAX_STEPS \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 1 \
      --learning_rate $LR \
      --warmup_steps 20 \
      --lr_scheduler_type constant_with_warmup \
      --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.0 \
      --bf16 \
      --logging_steps 10 \
      --save_strategy no \
      --report_to none \
      --seed 42
done

python blythe/tools/eval_ppl_opt.py --name no-finetune --seq_len $SEQ \
    --data blythe/data/pg19_test_opt.bin --out blythe/results/ppl_opt.jsonl
for method in lora jenga; do
  python blythe/tools/eval_ppl_opt.py --name $method --seq_len $SEQ \
      --adapter blythe/runs/opt-1.3b-${SEQ}-${method} \
      --data blythe/data/pg19_test_opt.bin --out blythe/results/ppl_opt.jsonl
done

python blythe/tools/summarize.py finetune | tee blythe/results/finetune_summary.txt
