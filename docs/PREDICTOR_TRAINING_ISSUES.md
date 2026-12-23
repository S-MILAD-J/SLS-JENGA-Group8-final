# Predictor-training issues: independent verification

**Scope.** This covers the predictor-*training* code of the authors' repo (`jenga/trainer/predictor_trainer.py`, `jenga/models/predictor.py`) and the four findings of our previous implementation.

**Nothing here changes any experiment of the reproduction.**

* Every experiment in this framework uses the authors' **released** Llama-2-7B predictor.
* The predictor is loaded strictly (all 384 tensors, biases included), SHA-256-pinned, frozen, and hash-checked before and after fine-tuning.
* No predictor is trained. No predictor-training experiment was launched.

## How each finding was verified

The finding was tested directly against the authors' classes with `predictor_ablation/verify_predictor_training_issues.py`. This is a CPU toy that runs in about one minute:

* It uses the real `PrunableAttnPredictor`, `PrunableAttnPredictorInfer` and `DynamicPruningPredictorTrainer`.
* The tiny stand-in model has dim 4, 2 heads, hidden 16 and 256 tokens.
* It prunes every 10 steps over 35 steps, with lr 2e-5.

It was run twice:

| Code | Command | Result (measured here, CPU) |
|---|---|---|
| authors' code + core hook patch | `--expect original` | 23 / 23 checks as expected: issues **present** |
| + optional correction patch | `--expect corrected` | 23 / 23 checks as expected: corrections **work** |

`tests/test_upstream_patches.py` re-runs both in the CPU test suite.

## F1: stale optimizer references after structural pruning (CONFIRMED)

**Code path.** `DynamicPruningPredictorTrainer.training_step` calls `PrunableAttnPredictor.prune_neurons` at `global_step % 100 == 0`. `_prune_one_linear` **replaces** `qlinear1/2` and `klinear1/2` with new, smaller `nn.Linear` modules. The optimizer was built at step 0 and still holds the old tensors.

**Effect (measured in the toy).**

* After the first pruning round, the new `qlinear2.weight` is not among the optimizer's parameters.
* Its maximum change between rounds is exactly 0.
* So in the authors' training, every pruned predictor layer stops learning after global step 100.

**Correction (optional patch, `JENGA_PRED_FIX_OPTIM=1`).**

* `refresh_optimizer_after_pruning()` removes the tensors that no longer exist from every param group.
* It adds the new ones to group 0 and drops the Adam state of the removed ones, so new tensors start with fresh moments.
* It logs "removed N stale, added M new".
* Toy result: the new weight is in the optimizer and changes by max |dW| = 1.3e-4 between rounds.

## F2: BF16 precision limits during predictor training (CONFIRMED)

**Code path.**

* `scripts/ablation-predictor/llama_rp.sh` passes `--bf16`, and the model is loaded in `torch.bfloat16`.
* The predictor's weights **and** its dead-neuron counters (`dead_count_*` buffers) are therefore stored in bf16.
* HF Trainer keeps no fp32 master copy for bf16-loaded weights.

**Effect (measured).**

* **Weight updates.** A bf16 tensor at 1.0 or 0.011 does not change in **any** element after 100 AdamW steps at lr 2e-5. A tensor at 0.002 changes in 96% of elements.
* **Weight changes in the toy.** Only 0.9% of `qlinear2` elements changed in the 6 steps before the first pruning. With fp32 weights, 25% changed. The remainder are dead-ReLU rows with zero gradient.
* **Counters.** A counter accumulated in bf16 ends at 405,504 instead of 407,025, a relative error of 0.37%. This shifts the death ratios that pruning thresholds act on.

**About `JENGA_HEADW_LR`.**

* This variable belongs to the previous project's *Headw* predictor variant: a learnable per-head weight `head_w` that starts at 1.0.
* That variant had its own optimizer group with lr 5e-3. The larger lr was a workaround: at 1.0, bf16 rounding swallows any lr-2e-5 update (see the first bullet above).
* It is **not** part of the corrections. Headw, Pool and Base-fix are not used anywhere in this framework, and setting `JENGA_HEADW_LR` makes `verify_upstream()` refuse to run.

**Correction (optional patch, `JENGA_PRED_FIX_FP32=1`).**

* `prepare_predictor_for_training()` casts every `PrunableAttnPredictor` (weights and counters) to fp32. The LLM stays bf16.
* `PrunableAttnPredictor.forward` casts its input to the predictor dtype and returns the output in the caller's dtype.
* With the fix off, both casts are no-ops.

## F3: an early evaluation silently discarded the checkpoint's biases (CONFIRMED, previous code only)

**Code path.**

* The released `predictor.pth` has 384 tensors: 192 weights and 192 biases.
* The training class `PrunableAttnPredictor` is built with `bias=False`.
* The first version of the previous project's `blythe/tools/eval_predictor.py` loaded the checkpoint into the training-model predictors with a non-strict copy, so the biases were skipped without an error.
* The inference class `PrunableAttnPredictorInfer` (bias=True) is what the authors' Jenga model uses, and it loads strictly.

**Effect.**

* In the toy, a `strict=False` load into the training class reports the 6 bias tensors as unexpected and drops them, and 4 buffers are missing.
* The Infer class loads all tensors strictly.

**Which experiments are affected.**

* Only that early predictor evaluation in the previous project.
* The authors' own Jenga models are not affected: they use the Infer class.
* No experiment here is affected, because `jrepro.checkpoints.load_predictor_strict()` fails on any unknown, uncovered or shape-mismatched key and checks equality after the copy.

**Correction.** Strict loading (already the default here). There is no change to the authors' code and no bias-enabled training.

## F4: suspected pruning-schedule error (DISPROVEN)

**Suspicion.** `prune_neurons` prints `forward_steps`, which counts predictor **forward calls**. With gradient checkpointing, each forward call runs twice. So it looked as if pruning ran at the wrong optimizer steps.

**Finding (measured).**

* Pruning is triggered by the Trainer's `global_step` (an optimizer step) at 10, 20 and 30 in the toy, i.e. 100, 200 and 300 in the real script, with thresholds 0.8, 0.75 and 0.70.
* `forward_steps` at those moments is 11, 10, 10 without checkpointing and 21, 20, 20 with checkpointing.
* It is used only in the guard `forward_steps < step_count_threshold`, which passes in both cases.

**Correction.** None needed. The schedule is unchanged. The optional patch only adds a `[prune-schedule] global_step=… round=… zero_ratio_thresh=…` log line, so that the two counters cannot be confused in logs.

## Which experiments are affected

| Experiment | F1 | F2 | F3 | F4 |
|---|---|---|---|---|
| Stage 2 / 4 memory and time (released predictor, frozen) | no | no | no (strict load) | no |
| Stage 2 / 4 PPL (dense model, released adapters) | no | no | no | no |
| Stage 5 PubMed fine-tuning (released predictor, frozen, hash-checked) | no | no | no | no |
| OPT Jenga (authors use a random predictor; nothing is loaded or trained) | no | no | no | no |
| Previous project's **retrained** predictors (Base / Pool / Headw / *-fix) | **yes** | **yes** | — | no |
| Previous project's early `eval_predictor.py` | — | — | **yes** | — |
| A future predictor-training ablation | **yes** | **yes** | — | no |

## Reproducing original and corrected behaviour independently

The corrections live in a separate patch set:

* `upstream/patches/optional-predictor-training/0101-predictor-training-fixes.patch`
* `0102-flash-block-head-dim.patch`, needed only by the train-predictor models when the predictor head dim is not 128.

Each flag defaults to OFF. With all flags off, the trainer is byte-for-byte the authors' code plus log lines.

```bash
# A. authors' behaviour: the clean checkout used by every experiment (core hook patch only)
PYTHONPATH=$JENGA_AE_DIR/src python predictor_ablation/verify_predictor_training_issues.py --expect original

# B. corrected behaviour: a SEPARATE checkout, never the one in cluster.env
git clone https://github.com/Pairshoe/Jenga-AE Jenga-AE-predfix && cd Jenga-AE-predfix
git checkout 23764a675c8a85ab5af546f4f0ea7c241550b335
git apply <repo>/upstream/patches/core/0001-selection-policy-hook.patch
git apply <repo>/upstream/patches/optional-predictor-training/0101-predictor-training-fixes.patch
git apply <repo>/upstream/patches/optional-predictor-training/0102-flash-block-head-dim.patch
JENGA_PRED_FIX=1 PYTHONPATH=$PWD/src python <repo>/predictor_ablation/verify_predictor_training_issues.py --expect corrected
# individually: JENGA_PRED_FIX_OPTIM=1 (F1 only) or JENGA_PRED_FIX_FP32=1 (F2 only)
```

For a later predictor ablation (**not run, needs approval**):

* Use `scripts/ablation-predictor/llama_rp.sh` in checkout B with `JENGA_PRED_FIX_OPTIM` and `JENGA_PRED_FIX_FP32` set in a 2×2 design.
* Keep the same data, schedule (100/200/300) and architecture (no biases).
* Compare against the released predictor with the evaluation that `jrepro` uses (strict load).

**Safety.** Every experiment script calls `verify_upstream(forbid_pred_fix=True)`, which aborts in any of these cases:

* the core patch is missing;
* the legacy `novelty.py` is present;
* any `JENGA_PRED_FIX*` flag is set;
* any legacy variable (`JENGA_MODE`, `JENGA_SPARSE`, `JENGA_PRED`, `JENGA_PRUNE_INTERVAL`, `JENGA_HEADW_LR`) is set.

These corrections are **bug fixes to a training tool**. They are kept apart from the selection-policy (Adaptive / Gradual / Linear) extension and are never reported as an algorithmic improvement.
