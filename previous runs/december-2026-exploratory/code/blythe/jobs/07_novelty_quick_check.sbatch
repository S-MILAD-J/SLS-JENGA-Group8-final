#!/bin/bash
#SBATCH --job-name=novelty-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
mkdir -p blythe/runs/check logs/novelty
CHECK_LOG=blythe/results/novelty_quick_check.txt
: > $CHECK_LOG
check () {
  local name=$1; shift
  echo "[$(date +%T)] CHECK: $name"
  if "$@" > "logs/novelty/check-${name}.log" 2>&1; then echo "PASS  $name" | tee -a $CHECK_LOG
  else echo "FAIL  $name   (see logs/novelty/check-${name}.log)" | tee -a $CHECK_LOG; tail -n 15 "logs/novelty/check-${name}.log"; fi
}
python blythe/tools/make_subset_bin.py blythe/data/test_pg19_2M.bin blythe/data/test_pg19_100k.bin --tokens 100000

check cpu_tests python blythe/tests/test_novelty_cpu.py
check cpu_tests_predictor_training python blythe/tests/test_predictor_training_cpu.py
check cpu_tests_prune_schedule python blythe/tests/test_prune_schedule_cpu.py

for mode in fixed gradual linear adaptive; do
  check memory_$mode env JENGA_MODE=$mode JENGA_LOG=1 \
    bash scripts/end2end-memory/llama-jenga.sh llama2 4096 check-$mode
  grep -q "reserve:" logs/end2end/memory/llama2-4096-check-$mode.log \
    && echo "PASS  memory_${mode}_log_has_reserve" | tee -a $CHECK_LOG \
    || echo "FAIL  memory_${mode}_log_has_reserve" | tee -a $CHECK_LOG
done

check eval_authors python blythe/tools/eval_predictor.py --predictor_path checkpoints/predictor \
    --name check-authors --n_samples 1 --out blythe/runs/check/eval.jsonl

for pred in pool headw; do
  check train_pred_$pred env JENGA_PRED=$pred python src/experiment/ablation/predictor/llama_rp.py \
      --model_name_or_path checkpoints/llama2 --output_dir blythe/runs/check/pred-$pred \
      --max_steps 5 --per_device_train_batch_size 1 --save_strategy no --learning_rate 2e-5 \
      --bf16 --model_max_length 4096 --flash_attention True --pool_size 64 --thresh 0.4 --report_to none
  check eval_pred_$pred env JENGA_PRED=$pred python blythe/tools/eval_predictor.py \
      --predictor_path blythe/runs/check/pred-$pred --name check-$pred --n_samples 1 \
      --out blythe/runs/check/eval.jsonl
done

check train_pred_fix env JENGA_PRED=headw JENGA_PRED_FIX=1 JENGA_PRUNE_INTERVAL=5 python src/experiment/ablation/predictor/llama_rp.py \
    --model_name_or_path checkpoints/llama2 --output_dir blythe/runs/check/pred-fix \
    --max_steps 12 --per_device_train_batch_size 1 --save_strategy no --learning_rate 2e-5 \
    --bf16 --model_max_length 4096 --flash_attention True --pool_size 64 --thresh 0.4 --report_to none
grep -q "optimizer refreshed after pruning" logs/novelty/check-train_pred_fix.log \
  && echo "PASS  pred_fix_optimizer_refreshed" | tee -a $CHECK_LOG \
  || echo "FAIL  pred_fix_optimizer_refreshed" | tee -a $CHECK_LOG
check pred_fix_head_w_trained python -c "
import torch; sd = torch.load('blythe/runs/check/pred-fix/predictor.pth', map_location='cpu')
w = torch.stack([v.float() for k, v in sd.items() if 'head_w' in k]); print(w.min(), w.max())
assert (w - 1).abs().max() > 1e-4, 'head_w still 1.0'"
check eval_pred_fix env JENGA_PRED=headw python blythe/tools/eval_predictor.py \
    --predictor_path blythe/runs/check/pred-fix --name check-fix --n_samples 1 \
    --out blythe/runs/check/eval.jsonl

check finetune_llama env JENGA_MODE=adaptive python blythe/tools/finetune_llama.py \
    --output_dir blythe/runs/check/ft-adaptive --model_max_length 8192 --n_train_docs 200 \
    --max_steps 3 --per_device_train_batch_size 1 --learning_rate 2e-5 --bf16 \
    --gradient_checkpointing True --save_strategy no --report_to none --logging_steps 1
check ppl_llama python src/experiment/end2end/accuracy/ppl.py --seq_len 8192 \
    --peft_model blythe/runs/check/ft-adaptive --data_path blythe/data/test_pg19_100k.bin

check train_pred_opt python src/experiment/ablation/predictor/opt_rp.py \
    --model_name_or_path checkpoints/opt-1.3b --output_dir blythe/runs/check/opt-pred \
    --max_steps 5 --per_device_train_batch_size 1 --save_strategy no --learning_rate 2e-5 \
    --bf16 --model_max_length 4096 --flash_attention True --pool_size 64 --thresh 0.4 --report_to none
check finetune_opt_trainedpred python blythe/tools/finetune_opt.py --method jenga \
    --predictor_path blythe/runs/check/opt-pred --model_name_or_path checkpoints/opt-1.3b \
    --output_dir blythe/runs/check/opt-ft --model_max_length 4096 --n_train_docs 200 --max_steps 3 \
    --per_device_train_batch_size 1 --learning_rate 1e-4 --bf16 --save_strategy no --report_to none
grep -q "skipped 0" logs/novelty/check-finetune_opt_trainedpred.log \
  && echo "PASS  opt_predictor_fully_loaded" | tee -a $CHECK_LOG \
  || echo "FAIL  opt_predictor_fully_loaded" | tee -a $CHECK_LOG

echo; echo "===== SUMMARY ====="; cat $CHECK_LOG
grep -q FAIL $CHECK_LOG && echo "Some checks FAILED: send the matching logs/novelty/check-*.log" || echo "All checks passed: go on to jobs 08-12."
