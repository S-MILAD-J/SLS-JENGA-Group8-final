#!/bin/bash
#SBATCH --job-name=jenga-opt-pred
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"

SEQ=4096
PRED_DIR=blythe/runs/opt-1.3b-${SEQ}-predictor

echo "[$(date +%T)] STEP 1: train the OPT predictor -> $PRED_DIR"
python src/experiment/ablation/predictor/opt_rp.py \
    --model_name_or_path checkpoints/opt-1.3b \
    --output_dir $PRED_DIR \
    --max_steps 400 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --save_strategy no \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_steps 20 \
    --lr_scheduler_type constant_with_warmup \
    --adam_beta1 0.9 --adam_beta2 0.95 \
    --logging_steps 10 \
    --bf16 \
    --model_max_length $SEQ \
    --flash_attention True \
    --pool_size 64 \
    --thresh 0.4 \
    --report_to none

if [[ ! -f $PRED_DIR/predictor.pth || ! -f $PRED_DIR/pruned_config.pth ]]; then
  echo "STEP 1 FAILED: predictor files missing in $PRED_DIR"; exit 1
fi
python - <<PY
import torch
cfg = torch.load("$PRED_DIR/pruned_config.pth")["layers"]
print("predictor sizes after pruning (first 3 layers):", cfg[:3])
PY

echo "[$(date +%T)] STEP 2: fine-tune with Jenga + trained predictor"
python blythe/tools/finetune_opt.py \
    --method jenga \
    --predictor_path $PRED_DIR \
    --model_name_or_path checkpoints/opt-1.3b \
    --output_dir blythe/runs/opt-1.3b-${SEQ}-jenga-trainedpred \
    --model_max_length $SEQ \
    --n_train_docs 5000 \
    --max_steps 1000 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --warmup_steps 20 \
    --lr_scheduler_type constant_with_warmup \
    --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.0 \
    --bf16 \
    --logging_steps 10 \
    --save_strategy no \
    --report_to none \
    --seed 42

echo "[$(date +%T)] STEP 3: perplexity"
python blythe/tools/eval_ppl_opt.py --name jenga-trainedpred --seq_len $SEQ \
    --adapter blythe/runs/opt-1.3b-${SEQ}-jenga-trainedpred \
    --data blythe/data/pg19_test_opt.bin --out blythe/results/ppl_opt.jsonl

python blythe/tools/summarize.py finetune | tee blythe/results/finetune_summary.txt
