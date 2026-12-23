#!/bin/bash
#SBATCH --job-name=novelty-ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=blythe/slurm_logs/%x_%j.log

source "$SLURM_SUBMIT_DIR/blythe/jobs/common.sh"
MODES=${@:-"fixed adaptive"}
SEQ=8192; STEPS=400
SEED=${SEED:-42}
PREDICTOR=${PREDICTOR:-checkpoints/predictor}
export JENGA_PRED=${JENGA_PRED:-base}
if [ ! -f "$PREDICTOR/predictor.pth" ] || [ ! -f "$PREDICTOR/pruned_config.pth" ]; then
  echo "MISSING predictor files in $PREDICTOR"; exit 1; fi
echo "predictor: $(readlink -f $PREDICTOR)  JENGA_PRED=$JENGA_PRED  predictor.pth: $(ls -l --time-style=+%F_%T $PREDICTOR/predictor.pth | awk '{print $5" bytes, "$6}')"
for mode in $MODES; do
  export JENGA_MODE=$mode
  RUN=$mode
  if [ "$mode" = fixed ] && [ -n "$JENGA_SPARSE" ]; then RUN=${RUN}-s${JENGA_SPARSE}; fi
  if [ "$SEED" != 42 ]; then RUN=${RUN}-seed${SEED}; fi
  if [ "$PREDICTOR" != checkpoints/predictor ]; then RUN=${RUN}-$(basename $PREDICTOR); fi
  OUT=blythe/runs/llama2-${SEQ}-ft-${RUN}
  echo "[$(date +%T)] FINE-TUNE Llama-2 ${SEQ}  JENGA_MODE=$mode  JENGA_SPARSE=${JENGA_SPARSE:-default}  seed=$SEED  predictor=$PREDICTOR ($JENGA_PRED)  steps=$STEPS  run=$RUN"
  python blythe/tools/finetune_llama.py --output_dir $OUT --model_max_length $SEQ --predictor_path $PREDICTOR \
      --max_steps $STEPS --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
      --learning_rate 2e-5 --warmup_steps 20 --lr_scheduler_type constant_with_warmup \
      --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.0 --bf16 --gradient_checkpointing True \
      --logging_steps 10 --save_strategy no --report_to none --seed $SEED \
    || { echo "FINE-TUNE FAILED for $RUN"; continue; }
  echo "[$(date +%T)] PPL  run=$RUN"
  python src/experiment/end2end/accuracy/ppl.py --seq_len $SEQ --peft_model $OUT \
      --data_path blythe/data/test_pg19_2M.bin > logs/end2end/accuracy/ppl-novelty-${RUN}-8k-${GPU_TAG}.log
done
unset JENGA_MODE
python blythe/tools/summarize.py novelty-ppl | tee blythe/results/novelty_ppl_summary.txt
