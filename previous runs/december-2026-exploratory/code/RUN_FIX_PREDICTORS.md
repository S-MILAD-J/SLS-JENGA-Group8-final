# Job 11 with the corrected predictors (base-fix, pool-fix) — run guide, 12 Dec 2026

Goal: fine-tune Llama-2-7B with Jenga (rule `fixed`), using our **already trained** corrected predictors
`blythe/runs/llama2-4096-predictor-base-fix` and `...-pool-fix`. **No predictor retraining, no reproduction or
token-selection reruns.**

Settings are identical to every earlier job 11 run, including the base/pool runs with the original predictors.
Nothing is changed in job 11 itself:

| setting | value |
| --- | --- |
| rule | `fixed`, share 0.4 (`JENGA_SPARSE` not set) |
| seed | 42 (default) |
| context | 8K (8192), RoPE as before |
| steps | 400, batch 1, lr 2e-5, warmup 20, betas 0.9/0.95, bf16, gradient checkpointing |
| data | the same RedPajama training subset; PPL on the same 2M-token PG19 subset with the authors' `ppl.py` |

Each run gets its own name (`fixed-llama2-4096-predictor-base-fix`, `fixed-llama2-4096-predictor-pool-fix`).
Every earlier result, log and adapter stays where it is, and nothing is overwritten.

## 0. Install the small update (login node, 1 minute)

```
source $JENGA_AE_DIR/blythe/config.sh
module load "$PYTHON_MODULE" && source "$VENV_DIR/bin/activate"
cd $REPO_DIR
unzip -o ~/jenga-update-fixpred-2026-12-12.zip -d .
```

It changes only 4 files, and none of them changes the training:
- `finetune_llama.py`: checks that the predictor loaded and logs which one was used.
- `11_novelty_ppl_llama2.sbatch`: stops early if the predictor folder is missing.
- `summarize.py` and `make_overview.py`: add the train time and predictor columns.

## 1. Check that the corrected checkpoints are there and are the right ones (CPU, seconds)

```
python blythe/tools/predictor_size.py blythe/runs/llama2-4096-predictor-base-fix blythe/runs/llama2-4096-predictor-pool-fix | grep -E "^==|TOTAL|first hidden|q1 min|VERDICT"
```

Expected (from the job 10 `-fix` results):

| folder | TOTAL (saved weights) | in the eval table | first layer | second layer (mean) |
| --- | --- | --- | --- | --- |
| `...-base-fix` | **169.6M** | 170.1M (+0.4M zero biases of the inference class) | 128 in 32/32 layers | ≈ 6,260 |
| `...-pool-fix` | ≈ **104.7M** | 105.1M | 128 in 32/32 layers | ≈ 6,325 |

If a folder is missing or the numbers differ, **stop**: the corrected checkpoints are not the ones from job 10 `-fix`.

## 2. Submit (two independent jobs, can run at the same time)

```
cd $REPO_DIR
sbatch --export=ALL,PREDICTOR=blythe/runs/llama2-4096-predictor-base-fix,JENGA_PRED=base blythe/jobs/11_novelty_ppl_llama2.sbatch fixed
sbatch --export=ALL,PREDICTOR=blythe/runs/llama2-4096-predictor-pool-fix,JENGA_PRED=pool blythe/jobs/11_novelty_ppl_llama2.sbatch fixed
```

**GPU time:** about 35–40 min per job (≈ 25 min fine-tuning at ~3.75 s/step, plus model loading and ~5 min PPL).
About 1h15 in total, or ~40 min of wall time if both run at once.

**Load check in the Slurm log** (`blythe/slurm_logs/novelty-ppl_<JOBID>.log`), near the top:
```
predictor: $JENGA_AE_DIR/blythe/runs/llama2-4096-predictor-base-fix  JENGA_PRED=base  predictor.pth: ...
[predictor] loaded 192 of 192 tensors
[predictor-check] {"predictor_path": ".../llama2-4096-predictor-base-fix", ..., "predictor_saved_params_M": 169.64, "predictor_params_in_model_M": 170.06}
```
For pool-fix: `.../llama2-4096-predictor-pool-fix`, `JENGA_PRED=pool`, 192 of 192 tensors, about 104.7 / 105.1M.
If the predictor does not load completely (for example a wrong `JENGA_PRED`), the job stops with an error instead of
training with a wrong predictor.

## 3. After both jobs: table and overview (no GPU)

```
python blythe/tools/summarize.py novelty-ppl | tee blythe/results/novelty_ppl_summary.txt
python blythe/tools/make_overview.py --pdf
```

`novelty_ppl.csv` is rebuilt from **all** job 11 logs, so every earlier row (fixed 6.452, adaptive 6.288, seeds,
s0.45, gradual/linear, original base/pool, if they were run) stays, and the two new rows are added. Columns:
- PPL;
- last train loss;
- **ms/step**;
- **train time (min)** (for earlier runs: ≈ steps × ms/step, marked ~);
- **peak reserved GiB** (with gradient checkpointing);
- **predictor**, with its parameter count.

## 4. Send back

```
tar czf $WORK_ROOT/fixpred_results_2026-12-12.tgz blythe/results/novelty_ppl* blythe/results/overview.* \
    logs/end2end/accuracy/ppl-novelty-fixed-llama2-4096-predictor-*-fix-8k-${GPU_TAG}.log \
    blythe/runs/llama2-8192-ft-fixed-llama2-4096-predictor-*-fix/train_summary.json \
    $(ls -t blythe/slurm_logs/novelty-ppl_*.log | head -2)
```
