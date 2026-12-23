#!/bin/bash
#SBATCH --job-name=s3-prep-data
#SBATCH --time=06:00:00
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
preflight
TAGS="${TAGS:-llama2 opt}"
if [ -z "${PUBMED_RAW:-}" ]; then
  snaps=( "$DATA_ROOT"/raw/pubmed/*/SOURCE.json )
  [ ${#snaps[@]} -eq 1 ] && [ -f "${snaps[0]}" ] || { echo "FATAL: set PUBMED_RAW (found ${#snaps[@]} snapshots below $DATA_ROOT/raw/pubmed; run scripts/download_pubmed.py first)" >&2; exit 2; }
  PUBMED_RAW="$(dirname "${snaps[0]}")"
fi
EXTRA=(); [ "${TEST_FULL:-0}" = 1 ] && EXTRA=(--test_full)
[ -f "$PUBMED_RAW/SOURCE.json" ] || { echo "FATAL: $PUBMED_RAW/SOURCE.json missing" >&2; exit 2; }
for tag in $TAGS; do
  case $tag in llama2) TOK="$LLAMA2_PATH";; opt) TOK="$OPT13_PATH";; *) echo "FATAL: unknown tag $tag" >&2; exit 2;; esac
  [ -f "$TOK/config.json" ] || { record_failure "tokenizer/model directory $TOK not found"; continue; }
  [ -f "$DATA_ROOT/pubmed/$tag/pubmed_test_ppl_2M.json" ] && { echo "pubmed/$tag exists, skipping"; } || \
  run_or_continue $PY scripts/prep_pubmed.py --source local --local_root "$PUBMED_RAW" --config section \
      --tokenizer "$TOK" --tag "$tag" --out "$DATA_ROOT/pubmed" "${EXTRA[@]}"
  [ -f "$DATA_ROOT/redpajama/$tag/redpajama_bench_L8192.json" ] && echo "redpajama/$tag exists, skipping" || \
  run_or_continue $PY scripts/prep_redpajama_bench.py --tokenizer "$TOK" --tag "$tag" \
      --rp_dir "$AUTHORS_DATASET_DIR/RedPajama-Data-1T-Sample" --out "$DATA_ROOT/redpajama"
done
PG="$AUTHORS_DATASET_DIR/PPL/test_pg19.bin"
[ -f "$PG" ] || record_failure "$PG not found"
for N in 2000000 122880; do
  [ -f "$DATA_ROOT/pg19/llama2/pg19_test_first$N.json" ] && echo "pg19 $N exists" || \
  run_or_continue $PY scripts/make_pg19_subset.py --src "$PG" --tokens $N --out "$DATA_ROOT/pg19" --tag llama2
done
VD=(); for tag in $TAGS; do VD+=("$DATA_ROOT/pubmed/$tag" "$DATA_ROOT/redpajama/$tag"); done
run_or_continue $PY scripts/validate_data.py "${VD[@]}" "$DATA_ROOT/pg19/llama2"
finish
