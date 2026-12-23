#!/bin/bash
#SBATCH --job-name=novelty-pred
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
SEQ=4096
STEPS=400

MODES=${@:-"base pool headw"}
if [ "${JENGA_PRED_FIX:-0}" = 0 ]; then SUFFIX=""; else SUFFIX="-fix"; fi
echo "JENGA_PRED_FIX=${JENGA_PRED_FIX:-0}  JENGA_HEADW_LR=${JENGA_HEADW_LR:-5e-3}  variants: $MODES"

for mode in $MODES; do
  export JENGA_PRED=$mode
  OUT=blythe/runs/llama2-${SEQ}-predictor-${mode}${SUFFIX}
  echo "[$(date +%T)] TRAIN predictor  JENGA_PRED=$mode  -> $OUT"
  python src/experiment/ablation/predictor/llama_rp.py \
      --model_name_or_path checkpoints/llama2 --output_dir $OUT \
      --max_steps $STEPS --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
      --save_strategy no --learning_rate 2e-5 --weight_decay 0.0 --warmup_steps 20 \
      --lr_scheduler_type constant_with_warmup --adam_beta1 0.9 --adam_beta2 0.95 \
      --logging_steps 10 --bf16 --model_max_length $SEQ --flash_attention True \
      --pool_size 64 --thresh 0.4 --report_to none \
    || { echo "TRAINING FAILED for $mode"; continue; }
  echo "[$(date +%T)] EVALUATE predictor  JENGA_PRED=$mode"
  if [ "$mode" = headw ]; then
    python -c "
import torch; sd = torch.load('$OUT/predictor.pth', map_location='cpu')
w = torch.stack([v.float() for k, v in sd.items() if 'head_w' in k])
print(f'[head_w] layers={len(w)} min={w.min():.4f} max={w.max():.4f} std={w.std():.4f}')
print('[head_w] WARNING: still all 1.0 -> P2 was not trained' if (w - 1).abs().max() < 1e-6 else '[head_w] OK: trained')"
  fi
  python blythe/tools/eval_predictor.py --predictor_path $OUT --name predictor-${mode}${SUFFIX} --seq_len $SEQ --n_samples 16
done
unset JENGA_PRED
python blythe/tools/summarize.py novelty-coverage | tee blythe/results/novelty_predictor_summary.txt
