#!/bin/bash
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/setup/env.sh"
cd "$HERE"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$RESULTS_ROOT/cpu_checks/$STAMP"
mkdir -p "$OUT"
SUMMARY="$OUT/SUMMARY.txt"; : > "$SUMMARY"
NFAIL=0
check() {
  local name=$1; shift
  echo "== $name"
  "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  tail -5 "$OUT/$name.log"
  if [ $rc -eq 0 ]; then echo "PASS  $name" | tee -a "$SUMMARY"
  else echo "FAIL  $name (exit $rc, log $OUT/$name.log)" | tee -a "$SUMMARY"; NFAIL=$((NFAIL+1)); fi
}
skip() { echo "SKIP  $1 ($2)" | tee -a "$SUMMARY"; }

check upstream python -c "from jrepro.upstream import verify_upstream; import json; print(json.dumps(verify_upstream(), indent=1, default=str))"
check preflight python scripts/preflight.py
check pytest python -m pytest -rA -q "${JREPRO_PYTEST_TARGET:-tests}"
ADAPTERS=()
for n in 8k 10k 12k 14k 16k; do for m in lora jenga; do
  [ -d "$RELEASED_ADAPTERS/$n/$m" ] && ADAPTERS+=("$RELEASED_ADAPTERS/$n/$m")
done; done
[ ${#ADAPTERS[@]} -gt 0 ] || echo "no released adapters found below $RELEASED_ADAPTERS" >> "$OUT/checkpoints.note"
check checkpoints python scripts/verify_checkpoints.py --predictor "$PREDICTOR_DIR" --adapters "${ADAPTERS[@]}" \
   --report "$OUT/checkpoints.json"
[ ${#ADAPTERS[@]} -gt 0 ] || { echo "FAIL  released adapters missing below $RELEASED_ADAPTERS" | tee -a "$SUMMARY"; NFAIL=$((NFAIL+1)); }
DATA_DIRS=$(ls -d "$DATA_ROOT"/pubmed/* "$DATA_ROOT"/redpajama/* "$DATA_ROOT"/pg19/* 2>/dev/null | grep -v '/raw' || true)
if [ -n "$DATA_DIRS" ]; then check data python scripts/validate_data.py $DATA_DIRS
else skip data "no prepared data yet; run 00_prep_data_cpu first, then re-run this script"; fi
syntax() { local bad=0; for f in slurm/*.sbatch slurm/*.sh setup/*.sh; do bash -n "$f" || { echo "SYNTAX ERROR $f"; bad=1; }; done; return $bad; }
check shell_syntax syntax
echo; echo "---- summary ($OUT) ----"; cat "$SUMMARY"
if [ $NFAIL -gt 0 ]; then echo "CPU checks FAILED: $NFAIL required check(s)"; exit 1; fi
echo "CPU checks passed"
