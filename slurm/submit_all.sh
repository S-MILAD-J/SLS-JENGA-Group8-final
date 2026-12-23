#!/bin/bash
set -eo pipefail
PHASE="${1:?data|orig|pubmed|ft}"; DO="${2:-}"
MODE="${MODE:-pilot}"; SEQ="${SEQ:-8192}"
case $MODE in pilot) TRIALS=3; SEEDS="42";; full) TRIALS=10; SEEDS="${SEEDS:-42 1 123}";; *) echo "MODE?"; exit 2;; esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
n=0
sub() {
  local var=$1; shift; n=$((n+1))
  if [ "$DO" = "--submit" ]; then local id; id=$(slurm/sub.sh "$@"); printf -v "$var" '%s' "$id"; echo "submitted $id: $*"
  else printf -v "$var" '%s' "<JOB$n>"; echo "slurm/sub.sh $*"; fi
}
dep() { echo "--dependency=$1"; }
case $PHASE in
data)
  sub P 00_prep_data_cpu.sbatch
  sub V 02_cpu_checks_cpu.sbatch -- "$(dep afterok:$P)"
  sub S 01_smoke_gpu.sbatch -- "$(dep afterok:$V)"
  echo "# STOP here. Return the logs (docs/operator/WARWICK_INSTRUCTIONS.md) before any other phase.";;
orig)
  FAMS="llama opt"
  for fam in $FAMS; do for pur in memory time; do
    sub _ 10_s2_verbatim.sbatch PURPOSE=$pur FAMILY=$fam TRIALS=$TRIALS
    for L in 4096 8192; do
      [ $pur = time ] && [ $L = 8192 ] && [ "${LEN8192_TIME:-1}" != 1 ] && continue
      sub _ 11_bench.sbatch DATASET=redpajama PURPOSE=$pur FAMILY=$fam LEN=$L TRIALS=$TRIALS
    done
  done; done
  sub _ 12_s2_ppl_pg19.sbatch LENGTHS=8192;;
pubmed)
  FAMS="llama"; [ "${OPT:-0}" = 1 ] && FAMS="llama opt"
  for fam in $FAMS; do for pur in memory time; do for L in 4096 8192; do
    [ $pur = time ] && [ $L = 8192 ] && [ "${LEN8192_TIME:-1}" != 1 ] && continue
    sub _ 11_bench.sbatch DATASET=pubmed PURPOSE=$pur FAMILY=$fam LEN=$L TRIALS=$TRIALS
  done; done; done
  sub _ 20_s4_ppl_released_pubmed.sbatch LENGTHS=8192;;
ft)
  case "${MLP:-sparse}" in sparse) FTJ=31_s5_finetune.sbatch; PPJ=32_s5_ppl_finetuned.sbatch;;
    dense) FTJ=42_s5_finetune_densemlp.sbatch; PPJ=43_s5_ppl_finetuned_densemlp.sbatch;;
    *) echo "MLP must be sparse or dense" >&2; exit 2;; esac
  echo "# Jenga MLP variant: ${MLP:-sparse}"
  sub C 30_s5_calibrate.sbatch SEQ=$SEQ
  JOBS=()
  for seed in $SEEDS; do
    for cfg in lora jenga-fixed jenga-adaptive; do sub J $FTJ CONFIG=$cfg SEED=$seed SEQ=$SEQ; JOBS+=("$J"); done
    sub J $FTJ CONFIG=jenga-matched SEED=$seed SEQ=$SEQ CALIB_JOB=$C -- "$(dep afterok:$C)"; JOBS+=("$J")
  done
  ALL=$(IFS=:; echo "${JOBS[*]}")
  sub _ $PPJ FT_JOBS=$ALL SEQ=$SEQ -- "$(dep afterany:$ALL)";;
*) echo "unknown phase $PHASE"; exit 2;;
esac
[ "$DO" = "--submit" ] || echo "# dry run: nothing submitted. Re-run with --submit."
