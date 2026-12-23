# Jenga on Blythe: reproduction + novelty (final bundle)

This zip has the same layout as the repo folder. Everything in it is meant to be unpacked **into the repo**:

```bash
# on Blythe, after config.sh has been read (or set WORK_ROOT by hand)
cd $WORK_ROOT/sls/Jenga-AE
unzip -o ~/jenga-sls-final.zip -d .          # overwrites blythe/ and the changed src/ files
python blythe/tests/test_novelty_cpu.py      # a few seconds, CPU only: must end with "All CPU checks passed."
```

The `blythe/` folder here is the version that already ran on Blythe: shared folder instead of the 2 GB home, `setuptools<70`, the FlashAttention wheel, the Hugging Face login check, `module load CUDA/12.1.1`, and partition `gpu`. `REPRODUCTION_REPORT.md` describes those fixes and the reproduction results. The only change to the reproduction scripts is that a `CUBLAS_STATUS_ALLOC_FAILED` error now also counts as out of memory (note 1 in the report).

**If no switch is set, every file behaves exactly like the original Jenga code**, so jobs 01–06 still reproduce the paper.

---

## 1. Folder layout

```
README.md                      this file
REPRODUCTION_REPORT.md         report of the reproduction run (jobs 01-06)
blythe/
  config.sh, 00_setup.sh, 01_download.sh, requirements-blythe.txt
  jobs/
    common.sh                  shared start of every job
    01..06_*.sbatch            REPRODUCTION (already done)
    07_novelty_quick_check     NOVELTY: run first, short version of everything (~30-45 min)
    08_novelty_memory_llama2   ideas 2/3: memory per rule, 4K and 8K
    09_novelty_coverage        ideas 2/3: share of the real attention kept per rule (no training)
    10_novelty_predictor_variants  P1/P2: retrain the predictor 3 ways, measure recall and size
    11_novelty_ppl_llama2      perplexity after a short 8K fine-tune, for the rules you choose
    12_opt_trained_predictor   idea 5 (optional): trained predictor for OPT-1.3B
  tools/
    summarize.py               all tables (reproduction + novelty)
    eval_predictor.py          NEW: recall / coverage / kept per rule and per predictor
    finetune_llama.py          NEW: short Llama-2 LoRA fine-tune with Jenga (for job 11)
    finetune_opt.py, opt_common.py   + --predictor_path (idea 5)
    eval_ppl_opt.py, prepare_pg19_opt.py, make_subset_bin.py
  tests/
    test_novelty_cpu.py        NEW: CPU checks of the new code (no GPU needed)
src/                           changed repo files (see section 3)
```

## 2. The novelty ideas and their switches

| Idea | What changes | Switch | Default (= original) |
|---|---|---|---|
| 2a gradual | layers 15→30 keep a share that drops exponentially (0.70→0.22, avg ≈ 0.40) | `JENGA_MODE=gradual` | `fixed` |
| 2b linear | the same, but straight line (0.60→0.20, avg ≈ 0.39) | `JENGA_MODE=linear` | `fixed` |
| 3 adaptive | keep blocks until 90% of the predicted score is covered, between 20% and 80% | `JENGA_MODE=adaptive` | `fixed` |
| P1 pool | predictor input = mean of the 64 tokens of a block (64× smaller first layer) | `JENGA_PRED=pool` | `base` |
| P2 headw | predictor learns one weight per attention head | `JENGA_PRED=headw` | `base` |
| 5 OPT predictor | OPT-1.3B gets a trained predictor (was random); fixes `HEAD_DIM` bug | `--predictor_path` | random |
| log | print how many blocks each layer keeps | `JENGA_LOG=1` | off |

Each idea can be tested **on its own**: change one switch, keep everything else the same.
`JENGA_PRED` must be the same when a predictor is trained and when it is used.

## 3. Changed repo files (`src/`)

| File | Change |
|---|---|
| `src/jenga/novelty.py` | NEW: the block-selection rules (ideas 2 and 3), shared by the model and the analysis |
| `src/jenga/models/modeling_llama.py` | the fixed `q_len_now = int(... * self.config.sparse)` line now calls `choose_num_blocks` |
| `src/jenga/models/predictor.py` | P1 and P2 in both predictor classes (training and inference) |
| `src/jenga/models/modeling_llama_train_predictor.py` | can build a pruned predictor (used by `eval_predictor.py`) |
| `src/experiment/ablation/predictor/llama_rp.py`, `opt_rp.py` | also train `head_w` (P2) |
| `src/jenga/ops/flash_block.py` | idea 5: `HEAD_DIM=128` → `HEAD_DIM=Dq` (OPT-1.3B has head size 64) |
| `src/jenga/models/modeling_opt.py` | idea 5: builds the predictor with its pruned sizes when one is loaded |

`novelty_repo_changes.diff` shows every changed line.

## 4. Order of the jobs

```bash
cd $WORK_ROOT/sls/Jenga-AE
sbatch blythe/jobs/07_novelty_quick_check.sbatch     # 1. wait: last lines must say "All checks passed"
sbatch blythe/jobs/08_novelty_memory_llama2.sbatch   # 2. these three can run at the same time
sbatch blythe/jobs/09_novelty_coverage.sbatch
sbatch blythe/jobs/10_novelty_predictor_variants.sbatch
sbatch blythe/jobs/11_novelty_ppl_llama2.sbatch fixed adaptive   # 3. 'fixed' + the best rule from 08/09
sbatch blythe/jobs/12_opt_trained_predictor.sbatch   # optional, with job 05
python blythe/tools/summarize.py novelty             # all novelty tables
```

| Job | Measures | Output | Time |
|---|---|---|---|
| 07 | nothing (crash test) | `blythe/results/novelty_quick_check.txt` | 30–45 min |
| 08 | memory + kept share per rule | `novelty_memory_summary.txt`, `novelty_memory.csv` | 20–30 min |
| 09 | kept share + coverage of the real attention per rule | `novelty_coverage_summary.txt` | 10–15 min |
| 10 | recall@0.4, loss, size of base / pool / headw predictors | `novelty_predictor_summary.txt` | 1.5–2.5 h |
| 11 | perplexity after a 400-step 8K fine-tune, per rule | `novelty_ppl_summary.txt` | ~1 h per rule |
| 12 | OPT perplexity with random vs trained predictor | `finetune_summary.txt` | ~1 h (+ job 05) |

## 5. Fix after the first run (job 09)

The first version of `eval_predictor.py` used the training model's predictor class, which has no biases. The authors' `predictor.pth` has 192 weights **and 192 biases**, so the biases were silently skipped (`loaded 192 tensors, skipped 192`) and the job 09 numbers were meaningless.

The script now uses the inference predictor class, with biases, the same one the real Jenga model uses. It also **stops with an error** if any tensor is skipped.

Job 08 (memory) and job 10's own predictors (base / pool / headw, trained and evaluated with the same class) were not affected. **Re-run job 09.**

## 6. What was checked before shipping

- `blythe/tests/test_novelty_cpu.py` passes (PyTorch on CPU). It checks:
  - the rules give the hand-computed numbers (25 blocks for fixed; 44→16 and 38→12 for the two decreasing rules; 3 and 8 for the two examples)
  - all predictor variants run forward and backward
  - a pruned, trained predictor loads into the inference predictor and gives the same scores
  - `head_w` is trained
- Every Python file compiles and every job file passes `bash -n`.
- **Not tested on a GPU yet.** That is what job 07 is for.

**Why not Kaggle?** Kaggle's free GPUs (T4, P100) are older than what Jenga needs. FlashAttention 2 and the Triton kernels need an Ampere-or-newer GPU (A100, L40, …), and Llama-2-7B does not fit for training in 16 GB. Two cheaper safety nets replace it:
- the CPU test, which runs anywhere with `pip install torch`, Kaggle CPU included
- job 07 on Blythe itself

---

## Update 2026-12-11: predictor-training fixes and more job 11 options

**Two bugs in the original predictor training** (found from the job 10 results, confirmed by `blythe/tests/test_predictor_training_cpu.py`, which runs the real `DynamicPruningPredictorTrainer` on CPU):

1. **Pruning makes the optimizer stale.** `prune_neurons()` replaces the predictor's `nn.Linear` layers with new modules, but the optimizer was built before training and still holds the old parameters. After the first pruning (step 100) the pruned layers are never updated again. This explains why the training loss stops falling after about step 130.
2. **Pure-bf16 training.** With `--bf16` the predictor weights, `head_w` and the dead-neuron counters are all bfloat16. Small Adam updates (lr 2e-5) are rounded away, and `head_w` never left 1.0.

**Fixes** in `src/jenga/trainer/predictor_trainer.py` (on by default, `JENGA_PRED_FIX=0` gives the original code):
- the optimizer is refreshed after every pruning (new parameters added, old ones removed);
- the predictor (weights, `head_w`, counters) is kept in float32 during training; the rest of the model stays bf16;
- `head_w` gets its own learning rate, `JENGA_HEADW_LR` (default 5e-3).

The authors' own predictor was trained with the same code, so it has the same problem.

**Job 10** now saves its results as `predictor-<mode>-fix`, so the old numbers stay in the table for comparison. It also prints whether `head_w` was trained. You can choose the variants: `sbatch blythe/jobs/10_novelty_predictor_variants.sbatch headw`.

**Job 11** has two new options (each run gets its own name, so nothing is overwritten):
- `sbatch --export=ALL,JENGA_SPARSE=0.45 blythe/jobs/11_novelty_ppl_llama2.sbatch fixed`: `fixed` at the same budget as `adaptive` (about 0.445 kept);
- `sbatch --export=ALL,SEED=1 blythe/jobs/11_novelty_ppl_llama2.sbatch fixed adaptive`: a second seed.

**Job 07** has three new checks: the new CPU test, plus a 12-step GPU training with pruning every 5 steps (`JENGA_PRUNE_INTERVAL=5`) that checks the optimizer refresh and that `head_w` moved.
