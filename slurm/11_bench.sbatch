#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --time=06:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
DATASET="${DATASET:?redpajama|pubmed}"; PURPOSE="${PURPOSE:?memory|time}"; FAMILY="${FAMILY:?llama|opt}"
LEN="${LEN:?4096|8192}"; TRIALS="${TRIALS:-3}"; METHODS="${METHODS:-lora,longlora,jenga}"; POLICY="${POLICY:-fixed}"
case $FAMILY in
  llama) MP="$LLAMA2_PATH"; TAG=llama2-7b; TOK=llama2; EXTRA=(--predictor_dir "$PREDICTOR_DIR");;
  opt)   MP="$OPT13_PATH";  TAG=opt-1.3b;  TOK=opt;    EXTRA=(--allow_random_opt_predictor);;
  *) echo "FATAL: FAMILY=$FAMILY" >&2; exit 2;;
esac
case $DATASET in
  redpajama) STAGE=s2_bench_redpajama; IN="$DATA_ROOT/redpajama/$TOK/redpajama_bench_L$LEN.json";;
  pubmed)    STAGE=s4_bench_pubmed;    IN="$DATA_ROOT/pubmed/$TOK/pubmed_train_bench_L$LEN.json";;
  *) echo "FATAL: DATASET=$DATASET" >&2; exit 2;;
esac
case $PURPOSE in memory|time) ;; *) echo "FATAL: PURPOSE=$PURPOSE" >&2; exit 2;; esac
[ -f "$IN" ] || { echo "FATAL: input artefact $IN not found (run 00_prep_data_cpu)" >&2; exit 2; }
[ "$POLICY" != fixed ] && STAGE="s6_bench_policies_$DATASET"
[ "${RETENTION:-0}" = 1 ] && EXTRA+=(--record_retention)
gpu_info
preflight --gpu
export OOM_OK=1
PLAN="$LOG_ROOT/plan_${JOBTAG}.sh"
$PY scripts/plan_bench.py --trials "$TRIALS" --methods "$METHODS" --seed 7 --python $PY -- \
   --stage "$STAGE" --purpose "$PURPOSE" --model_family "$FAMILY" --model_path "$MP" --model_tag "$TAG" \
   --seq_len "$LEN" --inputs "$IN" --warmup "${WARMUP:-2}" --measure "${MEASURE:-3}" --policy "$POLICY" \
   "${EXTRA[@]}" > "$PLAN" || { echo "FATAL: plan_bench.py failed" >&2; exit 3; }
NCMD=$(grep -c . "$PLAN")
NEXP=$(( TRIALS * $(echo "$METHODS" | tr ',' '\n' | grep -c .) ))
[ "$NCMD" -eq "$NEXP" ] && [ "$NCMD" -gt 0 ] || { echo "FATAL: plan has $NCMD commands, expected $NEXP" >&2; exit 3; }
cat "$PLAN"
while IFS= read -r cmd; do run_or_continue bash -c "$cmd" </dev/null; done < "$PLAN"
finish
