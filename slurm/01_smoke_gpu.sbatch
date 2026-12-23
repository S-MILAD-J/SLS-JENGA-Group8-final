#!/bin/bash
#SBATCH --job-name=smoke-gpu
#SBATCH --time=02:30:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
gpu_info
preflight --gpu
RP="$DATA_ROOT/redpajama/llama2"; PM="$DATA_ROOT/pubmed/llama2"
run_or_continue $PY scripts/verify_checkpoints.py --predictor "$PREDICTOR_DIR" \
   --adapters "$RELEASED_ADAPTERS"/8k/lora "$RELEASED_ADAPTERS"/8k/jenga \
   --report "$RUNS_ROOT/smoke_checkpoints/checkpoints_${JOBTAG}.json"
for purpose in memory time; do for m in lora longlora jenga; do
  OOM_OK=1 run_or_continue $PY scripts/bench_step.py --stage smoke_bench --purpose $purpose --model_family llama \
     --model_path "$LLAMA2_PATH" --model_tag llama2-7b --method $m --seq_len 4096 \
     --inputs "$RP/redpajama_bench_L4096.json" --trial 0 --warmup 1 --measure 1 --predictor_dir "$PREDICTOR_DIR"
done; done
OOM_OK=1 run_or_continue $PY scripts/bench_step.py --stage smoke_bench --purpose memory --model_family opt \
   --model_path "$OPT13_PATH" --model_tag opt-1.3b --method jenga --seq_len 4096 --allow_random_opt_predictor \
   --inputs "$DATA_ROOT/redpajama/opt/redpajama_bench_L4096.json" --trial 0 --warmup 1 --measure 1
for pol in fixed adaptive; do
  run_or_continue $PY scripts/bench_step.py --stage smoke_bench --purpose memory --model_family llama \
     --model_path "$LLAMA2_PATH" --model_tag llama2-7b --method jenga --seq_len 8192 --policy $pol \
     --record_retention --inputs "$PM/pubmed_train_bench_L8192.json" --trial 0 --warmup 1 --measure 1 \
     --predictor_dir "$PREDICTOR_DIR"
done
run_or_continue $PY scripts/eval_ppl.py --stage smoke_ppl --name released-jenga-8k --base_model "$LLAMA2_PATH" \
   --adapter "$RELEASED_ADAPTERS/8k/jenga" --adapter_origin released \
   --data "$DATA_ROOT/pg19/llama2/pg19_test_first122880.json" --seq_len 8192
run_or_continue $PY scripts/calibrate_retention.py --stage smoke_calibration --model_path "$LLAMA2_PATH" \
   --predictor_dir "$PREDICTOR_DIR" --data "$PM/pubmed_val_calib_L8192.json" --seq_len 8192 --n_chunks 4
OOM_OK=1 run_or_continue $PY scripts/finetune.py --smoke --model_path "$LLAMA2_PATH" --predictor_dir "$PREDICTOR_DIR" \
   --train_data "$PM/pubmed_train_ft_L8192.json" --method lora --seq_len 8192 --seed 42
run_or_continue $PY scripts/finetune.py --smoke --model_path "$LLAMA2_PATH" --predictor_dir "$PREDICTOR_DIR" \
   --train_data "$PM/pubmed_train_ft_L8192.json" --method jenga --policy adaptive --seq_len 8192 --seed 42
if ADA=$($PY scripts/list_runs.py s5_smoke --completed --slurm_job "$JOBTAG" --name jenga-adaptive-L8192-seed42 --expect_one); then
  run_or_continue $PY scripts/eval_ppl.py --stage smoke_ppl --name smoke-ft-adapter --base_model "$LLAMA2_PATH" \
     --adapter "$RUNS_ROOT/$ADA/adapter" --adapter_origin finetuned --adapter_run "$RUNS_ROOT/$ADA" \
     --data "$PM/pubmed_test_ppl_2M.json" --seq_len 8192 --max_tokens 122880
else
  record_failure "no unique completed jenga-adaptive smoke fine-tuning run of job $JOBTAG; adapter PPL not evaluated"
fi
echo; echo "Smoke runs of THIS job ($JOBTAG):"
for st in smoke_bench smoke_ppl smoke_calibration s5_smoke; do $PY scripts/list_runs.py $st --slurm_job "$JOBTAG"; done
LORA_FT=$($PY scripts/list_runs.py s5_smoke --slurm_job "$JOBTAG" --name lora-L8192-seed42 | awk '{print $1}')
echo "8192 fine-tuning decision: dense LoRA smoke status = ${LORA_FT:-missing} (completed -> SEQ=8192; oom -> SEQ=4096 for ALL configs)"
finish
