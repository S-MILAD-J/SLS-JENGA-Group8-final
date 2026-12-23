#!/bin/bash
#SBATCH --job-name=s5-ppl-densemlp
#SBATCH --time=06:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
SEQ="${SEQ:-8192}"
if [ -z "${SELECT:-}" ]; then
  [ -n "${FT_JOBS:-}" ] || { echo "FATAL: set SELECT or FT_JOBS" >&2; exit 2; }
  SELECT="$RESULTS_ROOT/selections/s5_ft_densemlp_resolved_${JOBTAG}.txt"
  : > "$SELECT"
  for j in ${FT_JOBS//:/ }; do
    if r=$($PY scripts/list_runs.py s5_finetune_pubmed_densemlp --completed --slurm_job "$j" --expect_one); then
      echo "$r" >> "$SELECT"
    else
      record_failure "fine-tuning job $j has no unique completed run"
    fi
  done
  echo "selection written to $SELECT:"; cat "$SELECT"
fi
[ -f "$SELECT" ] || { echo "FATAL: selection file $SELECT not found" >&2; exit 2; }
mapfile -t RUNS < <(grep -v '^\s*#' "$SELECT" | sed '/^\s*$/d')
if [ ${#RUNS[@]} -eq 0 ]; then record_failure "selection $SELECT is empty: no adapter to evaluate"; finish; fi
gpu_info
preflight --gpu
for RD in "${RUNS[@]}"; do
  [ -d "$RD" ] || RD="$RUNS_ROOT/$RD"
  INFO=$($PY - "$RD" "$SEQ" <<'PY'
import json, os, sys
d, seq = sys.argv[1], int(sys.argv[2])
st = json.load(open(os.path.join(d, "status.json")))["status"]
cfg = json.load(open(os.path.join(d, "manifest.json")))["config"]
if st != "completed": sys.exit(f"run {d} is {st}")
if cfg["seq_len"] != seq: sys.exit(f"run {d} has seq_len {cfg['seq_len']} != SEQ {seq}")
if not os.path.isfile(os.path.join(d, "adapter", "adapter_config.json")): sys.exit(f"run {d} has no saved adapter")
print(f"{cfg['label']}-seed{cfg['seed']}")
PY
) || { record_failure "unusable fine-tuning run $RD"; continue; }
  run_or_continue $PY scripts/eval_ppl.py --stage s5_ppl_finetuned_pubmed_densemlp --name "ft-$INFO" --base_model "$LLAMA2_PATH" \
     --adapter "$RD/adapter" --adapter_origin finetuned --adapter_run "$RD" \
     --data "$DATA_ROOT/pubmed/llama2/pubmed_test_ppl_2M.json" --seq_len "$SEQ"
  if [ "${PG19:-0}" = 1 ]; then
    run_or_continue $PY scripts/eval_ppl.py --stage s5_ppl_finetuned_pg19_densemlp --name "ft-$INFO" \
       --base_model "$LLAMA2_PATH" --adapter "$RD/adapter" --adapter_origin finetuned --adapter_run "$RD" \
       --data "$DATA_ROOT/pg19/llama2/pg19_test_first2000000.json" --seq_len "$SEQ"
  fi
done
finish
