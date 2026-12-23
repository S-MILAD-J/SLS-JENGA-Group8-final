#!/bin/bash
set -euo pipefail
[ -f slurm/31_s5_finetune.sbatch ] && [ -f slurm/submit_all.sh ] && [ -f scripts/finetune.py ] \
  || { echo "FATAL: run this from the repository root" >&2; exit 2; }
grep -q -- "--jenga_mlp_mode" scripts/finetune.py || { echo "FATAL: finetune.py has no --jenga_mlp_mode" >&2; exit 2; }
grep -q -- "--stage" scripts/finetune.py || { echo "FATAL: finetune.py has no --stage" >&2; exit 2; }
for f in slurm/31_s5_finetune.sbatch slurm/32_s5_ppl_finetuned.sbatch slurm/submit_all.sh scripts/aggregate.py; do
  [ -f "$f.bak_densemlp" ] || cp -p "$f" "$f.bak_densemlp"
done
python3 - <<'PY'
import os, sys
def rep(s, old, new, what, count=1):
    if new in s and old not in s:
        return s
    if s.count(old) != count:
        sys.exit(f"FATAL: could not find the expected text for: {what} (found {s.count(old)}, expected {count}). Nothing more changed.")
    return s.replace(old, new)

s = open("slurm/31_s5_finetune.sbatch").read()
s = rep(s, "#SBATCH --job-name=s5-finetune", "#SBATCH --job-name=s5-ft-densemlp", "42 job name")
s = rep(s, "ARGS=(--model_path", "ARGS=(--stage s5_finetune_pubmed_densemlp --jenga_mlp_mode time-script --model_path", "42 args")
s = "\n".join([s.split("\n", 1)[0],
    "# DENSE-MLP variant of 31_s5_finetune.sbatch (added 22 Dec after the dense-MLP diagnostic, job 41).",
    "# Jenga uses the time-script model (dense MLP, exact MLP gradients; attention block sparsity unchanged).",
    "# Runs go to stage s5_finetune_pubmed_densemlp so they never mix with the pilot's memory-script runs.",
    s.split("\n", 1)[1]])
open("slurm/42_s5_finetune_densemlp.sbatch", "w").write(s); os.chmod("slurm/42_s5_finetune_densemlp.sbatch", 0o755)

s = open("slurm/32_s5_ppl_finetuned.sbatch").read()
s = rep(s, "#SBATCH --job-name=s5-ppl-ft", "#SBATCH --job-name=s5-ppl-densemlp", "43 job name")
s = rep(s, "list_runs.py s5_finetune_pubmed --completed", "list_runs.py s5_finetune_pubmed_densemlp --completed", "43 run lookup")
s = rep(s, "s5_ft_resolved_${JOBTAG}.txt", "s5_ft_densemlp_resolved_${JOBTAG}.txt", "43 selection file")
s = rep(s, "--stage s5_ppl_finetuned_pubmed ", "--stage s5_ppl_finetuned_pubmed_densemlp ", "43 PubMed stage")
s = s.replace("--stage s5_ppl_finetuned_pg19 ", "--stage s5_ppl_finetuned_pg19_densemlp ")
s = "\n".join([s.split("\n", 1)[0],
    "# DENSE-MLP variant of 32_s5_ppl_finetuned.sbatch: reads stage s5_finetune_pubmed_densemlp (job 42),",
    "# writes s5_ppl_finetuned_pubmed_densemlp. Otherwise identical.",
    s.split("\n", 1)[1]])
open("slurm/43_s5_ppl_finetuned_densemlp.sbatch", "w").write(s); os.chmod("slurm/43_s5_ppl_finetuned_densemlp.sbatch", 0o755)

p = "slurm/submit_all.sh"; s = open(p).read()
s = rep(s, "ft)\n  sub C 30_s5_calibrate.sbatch SEQ=$SEQ",
 'ft)\n  case "${MLP:-sparse}" in sparse) FTJ=31_s5_finetune.sbatch; PPJ=32_s5_ppl_finetuned.sbatch;;\n'
 '    dense) FTJ=42_s5_finetune_densemlp.sbatch; PPJ=43_s5_ppl_finetuned_densemlp.sbatch;;\n'
 '    *) echo "MLP must be sparse or dense" >&2; exit 2;; esac\n'
 '  echo "# Jenga MLP variant: ${MLP:-sparse}"\n'
 '  sub C 30_s5_calibrate.sbatch SEQ=$SEQ', "submit_all ft header")
s = rep(s, "sub J 31_s5_finetune.sbatch CONFIG=$cfg", "sub J $FTJ CONFIG=$cfg", "submit_all ft configs")
s = rep(s, "sub J 31_s5_finetune.sbatch CONFIG=jenga-matched", "sub J $FTJ CONFIG=jenga-matched", "submit_all ft matched")
s = rep(s, "sub _ 32_s5_ppl_finetuned.sbatch FT_JOBS", "sub _ $PPJ FT_JOBS", "submit_all ft ppl")
open(p, "w").write(s)

p = "scripts/aggregate.py"; s = open(p).read()
s = rep(s, '''               "predictor_sha256": m.get("predictor_sha256"),\n''',
 '''               "predictor_sha256": m.get("predictor_sha256"),\n'''
 '''               "jenga_mlp_mode": r["manifest"].get("config", {}).get("jenga_mlp_mode"),\n''', "aggregate record")
s = rep(s, '''        preds = {x["predictor_sha256"] for lab, x in recs.items() if lab != "lora"}''',
 '''        modes = {x["jenga_mlp_mode"] for lab, x in recs.items() if lab != "lora"}\n'''
 '''        if len(modes) > 1:\n'''
 '''            problems.append(f"seed {s}: Jenga runs use different MLP variants {modes} (do not mix)")\n'''
 '''        preds = {x["predictor_sha256"] for lab, x in recs.items() if lab != "lora"}''', "aggregate check")
open(p, "w").write(s)
print("1. slurm/42_s5_finetune_densemlp.sbatch and 43_s5_ppl_finetuned_densemlp.sbatch written")
print("2. submit_all.sh: MLP=dense option added (default unchanged); aggregate.py: MLP-variant check added")
PY
bash -n slurm/42_s5_finetune_densemlp.sbatch slurm/43_s5_ppl_finetuned_densemlp.sbatch slurm/submit_all.sh
python3 -m py_compile scripts/aggregate.py
n=$(MODE=full SEEDS="42 1 123" MLP=dense bash slurm/submit_all.sh ft | grep -c "42_s5_finetune_densemlp.sbatch")
[ "$n" = 12 ] || { echo "FATAL: dry run lists $n dense fine-tuning jobs, expected 12" >&2; exit 3; }
echo "3. syntax OK; dry run lists 12 dense-MLP fine-tuning jobs. Nothing was submitted."
