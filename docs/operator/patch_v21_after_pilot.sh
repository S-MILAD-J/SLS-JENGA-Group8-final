#!/usr/bin/env bash
set -eo pipefail
[[ -f setup/env.sh && -f scripts/run_upstream_verbatim.py && -f scripts/finetune.py && -f slurm/common.sh ]] \
  || { echo "Run this from the jenga-sls-repro folder."; exit 2; }
for need in '"--jenga_mlp_mode"' '"--stage"'; do grep -q "add_argument($need" scripts/finetune.py || { echo "finetune.py lacks $need; stop."; exit 2; }; done
grep -q '"--expect_one"' scripts/list_runs.py && grep -q '"--name"' scripts/list_runs.py || { echo "list_runs.py lacks --name/--expect_one; stop."; exit 2; }
python3 - <<'PY'
from pathlib import Path
p = Path("scripts/run_upstream_verbatim.py"); s = p.read_text()
old = '        oom = "out of memory" in (p.stdout + text).lower()\n'
new = ('        low = (p.stdout + text).lower()        # cuBLAS reports a full GPU as CUBLAS_STATUS_ALLOC_FAILED\n'
       '        oom = "out of memory" in low or "cublas_status_alloc_failed" in low\n')
if new in s:
    print("1. run_upstream_verbatim.py already patched")
else:
    if s.count(old) != 1:
        raise SystemExit("1. unexpected run_upstream_verbatim.py content; nothing changed. Stop.")
    s2 = s.replace(old, new); compile(s2, str(p), "exec"); p.write_text(s2)
    print("1. run_upstream_verbatim.py patched (CUBLAS_STATUS_ALLOC_FAILED -> oom)")
PY
J=slurm/41_s5_diag_dense_mlp.sbatch
TMP=$(mktemp)
cat > "$TMP" <<'EOF41'
#!/bin/bash
#SBATCH --job-name=s5-diag-mlp
#SBATCH --time=04:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
CONFIGS="${CONFIGS:-fixed adaptive}"; SEED="${SEED:-42}"; SEQ="${SEQ:-8192}"
TRAIN="$DATA_ROOT/pubmed/llama2/pubmed_train_ft_L$SEQ.json"; TEST="$DATA_ROOT/pubmed/llama2/pubmed_test_ppl_2M.json"
[ -f "$TRAIN" ] && [ -f "$TEST" ] || { echo "FATAL: PubMed artefacts missing" >&2; exit 2; }
gpu_info
preflight --gpu
for pol in $CONFIGS; do
  case $pol in fixed) EXTRA=(--sparse 0.4);; adaptive) EXTRA=(--coverage 0.9 --min_frac 0.2 --max_frac 0.8);;
    *) record_failure "unknown policy $pol"; continue;; esac
  run_or_continue $PY scripts/finetune.py --stage s5_diag_densemlp --model_path "$LLAMA2_PATH" \
     --predictor_dir "$PREDICTOR_DIR" --train_data "$TRAIN" --method jenga --policy $pol "${EXTRA[@]}" \
     --jenga_mlp_mode time-script --seq_len "$SEQ" --steps 400 --seed "$SEED"
  if R=$($PY scripts/list_runs.py s5_diag_densemlp --completed --slurm_job "$JOBTAG" \
           --name "jenga-$pol-L$SEQ-seed$SEED" --expect_one); then
    run_or_continue $PY scripts/eval_ppl.py --stage s5_diag_densemlp_ppl --name "ft-jenga-$pol-densemlp-seed$SEED" \
       --base_model "$LLAMA2_PATH" --adapter "$RUNS_ROOT/$R/adapter" --adapter_origin finetuned \
       --adapter_run "$RUNS_ROOT/$R" --data "$TEST" --seq_len "$SEQ"
  else
    record_failure "no unique completed dense-MLP $pol fine-tuning run in job $JOBTAG"
  fi
done
finish
EOF41
if [ -f "$J" ]; then cmp -s "$TMP" "$J" && echo "2. $J already present" || { echo "2. $J exists with other content; stop."; rm -f "$TMP"; exit 2; }
else cp "$TMP" "$J"; echo "2. $J added"; fi
rm -f "$TMP"
bash -n "$J" && python3 -m py_compile scripts/run_upstream_verbatim.py && echo "3. syntax OK. Nothing was submitted."
