# Pruning schedule and predictor size: check of 12 Dec 2026

Code checked: `jenga-all-2026-12-12.zip` (`src/jenga/trainer/predictor_trainer.py`, `src/jenga/models/predictor.py`,
`src/jenga/models/modeling_llama_train_predictor.py`, `src/experiment/ablation/predictor/llama_rp.py`, job 10).
No GPU was used. The job 10 Slurm log is on Blythe, so its numbers below come from the part 1 report.
The `check-train_pred_*.log` files here are the 5-step quick checks and contain no pruning lines.

## 1. Verdict: the schedule is correct. "Pruning ran only once" was a misreading

**How it is scheduled.** `DynamicPruningPredictorTrainer.compute_loss` runs the predictor's forward (inside
`super().compute_loss`), then, if `global_step > 0`, `global_step % 100 == 0` and `global_step < 620`, it calls
`prune_neurons()` on all 32 predictors. HF Trainer increments `global_step` only after the optimizer step,
so the forward that runs during the 101st optimizer step sees `global_step = 100`. With 400 steps this gives
three rounds: 100, 200 and 300, with thresholds 0.80, 0.75 and 0.70.

**What the old log printed.** `[prune_neurons] step=...` printed `self.forward_steps`: the number of
predictor forward calls since the last pruning. It is reset to 0 after each pruning. Llama predictor training
uses gradient checkpointing (`llama_rp.py` lines 137–139, reentrant, as in transformers 4.45), and the
predictor sits inside the checkpointed decoder layer. So every training step calls it twice: once in the
forward and once in the recomputation during backward.

| Round | global_step | forward_steps when pruning | Why |
| --- | --- | --- | --- |
| 1 | 100 | **201** | 100 steps × 2, plus the forward of step 100 (its recomputation has not run yet) |
| 2 | 200 | **200** | recomputation of step 100 + 99 steps × 2 + forward of step 200 |
| 3 | 300 | **200** | same |

That is 32 lines with 201 and 64 lines with 200. The part 1 report saw exactly that: "step 201 (32 lines), step 200
(64 lines)". So your interpretation is right on both points: the counter resets, and checkpointing doubles it.

**Reproduced on CPU** with the real `DynamicPruningPredictorTrainer` and HF Trainer
(`blythe/tests/test_prune_schedule_cpu.py`, interval 10 instead of 100; torch 2.x CPU, transformers 4.45.2):

```
gradient checkpointing, GA=1:   pruned at global_step 10, 20, 30, forward_steps 21, 20, 20   (job 10: 201, 200, 200)
no checkpointing, GA=1:         forward_steps 11, 10, 10
gradient checkpointing, GA=4:   schedule reached 4x per step, pruned once per step, 3 extra calls skipped
```

All 8 checks pass. The two existing CPU tests (`test_novelty_cpu.py`, `test_predictor_training_cpu.py`) still pass
with the logging change.

## 2. Can it prune more than once per scheduled step?

- **Job 10 (batch 1, `gradient_accumulation_steps 1`)**: no. `compute_loss` runs once per `global_step` value,
  so the schedule fires exactly once at 100, 200 and 300.
- **With gradient accumulation (GA > 1)**: `global_step` stays the same for all GA micro-batches, so the
  condition is true GA times in a row. Only the first call prunes. It resets `forward_steps` to 0, and the next
  micro-batches see `forward_steps` of 1–2 per micro-batch (2–4 with checkpointing), which is below
  `step_count_threshold = 100`. So the guard skips them. This holds as long as 2 × GA < 100. The only side effect is
  that `refresh_optimizer_after_pruning` runs GA times; the extra calls add 0 tensors and are harmless.
- **Side note, not a bug:** pruning happens between the forward and the backward of the same step. With reentrant
  checkpointing, the backward of that one step recomputes the layer with the already-pruned predictor, so its
  gradient goes to the new layers. One step out of 100, and it trains fine (the CPU test runs through it).

**Conclusion:** no scheduling bug, so the pruning logic is unchanged. Only logging was added.

## 3. Logging change (behaviour unchanged)

```
[prune-schedule] global_step=100 round=1 zero_ratio_thresh=0.80 call 1 for this step (gradient_accumulation_steps=1)
[prune_neurons] model.layers.0.self_attn.predictor global_step=100 forward_steps=201 zero_ratio_thresh=0.8
[prune_neurons] model.layers.5.self_attn.predictor SKIP global_step=100 forward_steps=2 < step_count_threshold=100
```

`SKIP` lines appear only when the guard stops a call (for example the extra micro-batches with GA > 1).
`prune_neurons()` gained two optional arguments (`global_step`, `layer_name`) that only affect the print.

## 4. Why our Base predictor is 178.2M (or 170.1M) and the authors' is 34.4M

**Counting is the same for both.** `eval_predictor.py` loads both through `pruned_config.pth` into the same
inference class and sums all `.predictor.` parameters over all 32 layers (weights + biases). Biases are a small
part: the authors' predictor has about 0.17M, and ours gets about 0.45M of zero biases from the inference class.
The quick check `check-eval_authors.log` (old script, biases skipped) gives 34,224,600 for the authors' weights alone.
So 34.2–34.4M against 178.2M is a real size difference, not a counting artefact. It is also not "unpruned vs
pruned": the fully unpruned base predictor would be 201.3M (as in `check-eval_pred_headw.log`, which only trained 5 steps).

**Where the parameters are.** With input 8192 (= 64 tokens × 128), d = 128, one layer has
`8192·q1 + q1·q2 + q2·128` (Q path) plus the same with k1, k2 (K path). Layer 15:

| Part of layer 15 | Ours (q1 = k1 = 128, q2 = 6773, k2 = 6753) | Authors (q1 = 3, k1 = 2, q2 = 2589, k2 = 2592) | Gap |
| --- | --- | --- | --- |
| first Linear (8192 → q1/k1) | 2.10M | 0.04M | 2.06M (42%) |
| second Linear (q1 → q2) | 1.73M | 0.01M | 1.72M (36%) |
| third Linear (q2 → 128) | 1.73M | 0.66M | 1.07M (22%) |
| total | **5.56M** (× 32 ≈ 178M) | **0.72M** | |

**About 78% of the gap comes from the first layer never being pruned** (q1 = k1 = 128 in every round). That
layer is 8192 × 128 per path, and q1 also multiplies the size of the second layer. The narrower second layer
(≈6,770 vs ≈2,590) is the rest.

**Why ours never prunes the first layer (my reading, not proven).** A unit is pruned when its pre-ReLU output is
≤ 0 in at least 80% / 75% / 70% of blocks. In the job 10 run (before the fix) the predictor barely trained: bf16 rounding
and the stale optimizer. So the first-layer units kept their random-init behaviour, roughly 50% "dead", and never reached
70%. The ~1,400 second-layer units that were pruned fit init statistics too: their input is a ReLU output, which
is always ≥ 0, so some units are negative most of the time from the start. The authors' predictor clearly learned
to switch almost all first-layer units off. Two other differences can also matter:
1. their `predictor.pth` has biases, but the released training class (`PrunableAttnPredictor`) uses `bias=False`,
   so their checkpoint was not made with exactly the released code (a learned negative bias makes a unit dead for
   every input);
2. they trained at 16K, and we train at 4K.

**170.1M vs 178.2M.** 178.2M is the job 10 number (before the fix) in the reports and the overview. I found no
170.1M in any file here. It probably comes from the `-fix` rerun of job 10. If so, with q1 = k1 = 128 it means an
average second layer of about 6,300 units instead of about 6,770: a bit more pruning, but the first layer is still not pruned.
To check, on the login node (CPU only, seconds):

```
python blythe/tools/predictor_size.py checkpoints/predictor blythe/runs/llama2-4096-predictor-base blythe/runs/llama2-4096-predictor-base-fix
```

It prints the total, the share of each Linear layer, and q1/q2/k1/k2 per layer from `pruned_config.pth`.

## 5. Suggested next steps (no GPU run started)

1. Run `predictor_size.py` (above) to confirm where 170.1M comes from and whether q1 is still 128 after the fix.
2. If q1 stays 128, the size gap is a training-dynamics question, not a schedule bug. Cheap options to discuss
   before any GPU time: log the first-layer death ratios at each round (one line of code, no extra cost),
   then decide whether to try biases in the training predictor or a longer sequence (closer to the authors).
3. Job 07 now also runs the new schedule test (`cpu_tests_prune_schedule`, CPU, about 10 s).

---

## 6. Follow-up (12 Dec, afternoon): first hidden layer after the fixes, and the bias question

Status of inputs: the Part 3 zip (`Novelty_results_part3_2026-12-11.zip`) has **not arrived** in the project yet,
and the `.pth` checkpoints are only on Blythe. So `predictor_size.py` could not be run on the real checkpoints
from here. The numbers 170.1M / 105.1M / 170.7M below are from your message (from `novelty_predictor_summary.txt`
in Part 3). They will be checked against the file when it arrives.

### 6.1 Run this on Blythe (login node, CPU only, a few seconds, no model loaded)

```
cd $WORK_ROOT/sls/Jenga-AE
python blythe/tools/predictor_size.py checkpoints/predictor \
    blythe/runs/llama2-4096-predictor-base      blythe/runs/llama2-4096-predictor-base-fix \
    blythe/runs/llama2-4096-predictor-pool      blythe/runs/llama2-4096-predictor-pool-fix \
    blythe/runs/llama2-4096-predictor-headw     blythe/runs/llama2-4096-predictor-headw-fix \
    | tee blythe/results/predictor_size.txt
```

(Skip folders that do not exist.) For each checkpoint it prints the size, the share per Linear layer,
**how many of the 32 layers still have q1 = k1 = 128**, the dtype, and statistics of the biases: none,
all zero, or nonzero, and how they compare with PyTorch's init range. The `CSV,` lines can be pasted into the report.
Tested here on synthetic checkpoints shaped like ours and like the authors'.

### 6.2 Does the first hidden layer stay at 128 after the fixes?

| Predictor | Status | Evidence |
| --- | --- | --- |
| base / headw **before** the fix (job 10) | **Confirmed: 128 in every pruning round** | job 10 log: no first-layer unit pruned; layer 15 pruned_config q1 = k1 = 128 (part 1 report) |
| base-fix (170.1M) | **Confirmed: still wide; average first layer at least 98 of 128.** Exactly 128: likely, not yet confirmed | arithmetic below |
| headw-fix (170.7M) | **Confirmed: average first layer at least 98 of 128.** Exactly 128: likely | arithmetic below |
| pool-fix (105.1M) | **Confirmed: average first layer at least 70 of 128.** Exactly 128: likely | arithmetic below |

Arithmetic: pruning only shrinks, so every q2, k2 ≤ 8192. One layer then has at most
`2·(in·x + x·8192 + 8192·128) + biases`, where x is the first-layer width. 170.1M / 32 layers = 5.32M per layer
needs x ≥ 97.7 on average (pool: in = 128, 105.1M → x ≥ 70.3). So after the fix the first layer is **nowhere near
the authors' 2–3**. If q1 = k1 = 128 exactly, the totals mean an average second layer of about 6,260 (base-fix),
6,300 (headw-fix) and 6,330 (pool-fix), against about 6,770 before the fix. That reading is likely but needs the 6.1 output.

So the training fixes (optimizer refresh, fp32) did **not** close the size gap. That is now the main open question.

### 6.3 Biases: the authors' checkpoint vs the released training code

**Confirmed (from code and logs):**
1. The released training predictor `PrunableAttnPredictor` creates all six Linear layers with `bias=False`. This is
   the authors' own code: the `-` lines in `novelty_repo_changes.diff` show it, and we did not change it.
2. `PredictorTrainer.save_model` saves every parameter with `requires_grad` and no buffers. A predictor trained with
   this code therefore saves **192 tensors (6 weights × 32 layers) and no biases**.
3. The authors' `checkpoints/predictor/predictor.pth` has **384 tensors: 192 weights + 192 biases**
   (`check-eval_authors.log`: "loaded 192 tensors, skipped 192", the skipped ones are `*.bias`).
   **So the authors' checkpoint was not produced by the released training code as it is.** Either their predictor
   was trained with a version that had biases, or biases were added afterwards (for example by saving the
   inference class).
4. More signs of different code versions: the inference class `PrunableAttnPredictorInfer` has biases, a default
   second-layer width of `dim*32` = 4096 instead of the training class's `dim*64` = 8192, and the Llama
   inference model builds it with `hidden_dim=512` instead of the training class's 128. With a pruned_config these
   defaults are overridden, so they do not change results, but they show that training and inference code were
   not kept in step.
5. **Our own pipeline is not affected by the missing biases.** When our bias-free checkpoints are loaded into
   the inference model (`finetune_llama.py`, `opt_common.py` via `from_pretrained`), the biases are missing from
   the checkpoint, and HF's `_init_weights` (present in both `modeling_llama.py` and `modeling_opt.py`) sets
   them to **zero**. I checked this on CPU with transformers 4.45.2 (missing Linear biases after `from_pretrained`:
   max|b| = 0.0 in fp32 and bf16). `eval_predictor.py` zeroes them explicitly. So our predictor behaves in
   inference exactly as in training.

**Hypotheses (not proven yet):**
- H1: the authors trained with biases, and a learned negative bias is what lets almost all first-layer units die
  (pre-ReLU ≤ 0 for ≥ 70–80% of blocks), so q1 is pruned to 2–3. Without a bias, a unit is "dead" only when
  w·x ≤ 0. For roughly centred inputs that is about 50% of blocks, below every threshold. **Test (CPU, seconds):**
  6.1 shows whether the authors' biases are nonzero, outside the init range (±0.011 for the first layer), and
  mostly negative in the first layer. Nonzero and mostly negative supports H1; all zero rules it out.
- H2: the authors' first layer may have started wider (512, as the inference code suggests) or been trained at 16K.
  This cannot be checked from the checkpoint alone, because the pruned_config only stores the final widths.
- H3: before the fix, the predictor barely trained (bf16 + stale optimizer), so pruning reflected init statistics.
  6.2 shows that the fix alone did not make the first layer prunable, so H3 explains at most part of the gap.

### 6.4 What I did not do

No GPU run and no change to the training architecture (biases, widths, thresholds) or the pruning logic. If H1 is
supported by 6.1, the next step to discuss is a single base predictor training with `bias=True`, behind an
environment switch so that the current runs stay reproducible. That would be a GPU run of about 15 minutes, and I
would only start it after your go-ahead.

---

## 7. Update after the Part 3 files arrived: confirmed from the real job 10 logs

Source: `Novelty_results_part3_2026-12-11.zip`, Slurm logs `novelty-pred_1567623.log` (before the fix) and
`novelty-pred_1570171.log` (`JENGA_PRED_FIX=1`). Parsed per variant and round:

| Predictor | Round 1 (step 100, 0.80) | Round 2 (step 200, 0.75) | Round 3 (step 300, 0.70) | Final 2nd layer | 1st layer |
| --- | --- | --- | --- | --- | --- |
| base, before fix | 1,346 removed | 50 | 42 | ≈ 6,754 | 128 |
| pool, before fix | 1,376 | 105 | 95 | ≈ 6,616 | 128 |
| headw, before fix | 1,346 | 50 | 42 | ≈ 6,754 | 128 |
| base-fix | 906 | 460 | 567 | ≈ 6,259 | 128 |
| pool-fix | 963 | 443 | 462 | ≈ 6,324 | 128 |
| headw-fix | 906 | 457 | 529 | ≈ 6,300 | 128 |

(Units removed per layer and path, averaged over 32 layers × 2 paths.)

**Now confirmed (no longer hypotheses):**
- Each run logs three rounds per variant with `forward_steps` 201 / 200 / 200 and thresholds 0.80 / 0.75 / 0.70,
  in that order. That is the schedule at global_step 100 / 200 / 300 (section 1).
- **The first hidden layer is exactly 128 in every layer of every predictor, before and after the fix.** Every round,
  every layer and both paths log `skip pruning: keep=128/128` (576 lines per run = 3 variants × 32 layers × 3 rounds × 2).
  No first-layer unit ever reaches the dead-ratio threshold.
- The predicted widths from section 6.2 (≈ 6,260 / 6,300 / 6,330 from 170.1M / 170.7M / 105.1M) match the log
  (6,259 / 6,300 / 6,324). So the parameter counts are fully explained by q1 = k1 = 128 plus these second-layer widths.
- With the fix, rounds 2 and 3 prune about 10× more than before (≈ 460–570 vs ≈ 45 units). This is consistent with
  the weights now really being trained between rounds.

**Still hypotheses:** H1 (the authors trained with biases) and H2 (a different width or sequence length). The only cheap
check left is `predictor_size.py` on `checkpoints/predictor` (section 6.1), for the authors' bias statistics.
`predictor_size.py` on our checkpoints is no longer needed for the first-layer question. It would only add the exact
per-layer widths.

Part 3 report §3.4, the short version, §4 and question 2 have been rewritten accordingly. The original is in `backup/`.
