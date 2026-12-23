# Stage 0 audit: what the paper, the released code and our previous implementation actually do

Sources read for this audit:

* **Paper**: Jenga, USENIX ATC '25, Section 6. Quotes below are from the PDF supplied with the task.
* **Released repo**: `Pairshoe/Jenga-AE` at commit `23764a675c8a85ab5af546f4f0ea7c241550b335`, read file by file.
* **Previous implementation**: the December 2026 bundle (`jenga-all`): `blythe/` jobs and tools, `src/` changes, reports.

Every statement is marked:

* **[C]** confirmed by reading code or text. File and line references are given where useful.
* **[A]** assumption or inference that could not be confirmed.

Dataset use was never inferred from a file name. It was traced from the loading call to the tensor that reaches the model.

## 1. Execution paths

### 1.1 Memory (paper Fig. 12)

The entry point is `scripts/end2end-memory/<family>-<method>.sh`, which calls `src/experiment/end2end/memory/<family>_<method>.py`, which runs `jenga/trainer/memory_profile.py`.

**Data path [C]**

1. `datasets.load_dataset("dataset/RedPajama-Data-1T-Sample")`, the local script-based loader, `train` split.
2. `.select(range(1000))`: the first 1000 documents.
3. `map(batched=True, num_proc=4)`: each of 4 contiguous shards of 250 docs becomes `tokenizer(eos.join(texts))`.
4. The result is padded to a multiple of L and reshaped with `view(-1, L)`.
5. Inputs are **real text**, not synthetic. Labels equal the inputs.

**Training loop [C]**

* HF Trainer with a seeded `RandomSampler`, after `seed_everything(42)`.
* The profiling trainer **exits after step index 3**, so 4 optimizer steps run.
* It prints allocated, peak and reserved memory before and after forward, backward and the optimizer step.

**Settings [C]**

* lr 2e-5, warmup 20, `constant_with_warmup`, betas 0.9/0.95, bf16, flash attention.
* No gradient checkpointing.
* LoRA r 8, alpha 16 on q, k, v, o. OPT targets include `out_proj`.
* Jenga `pool_size 64`, `thresh 0.4`. LongLoRA `block_ratio 0.25`.
* `max_steps 2400` and `save_steps 400` are passed but are never reached.

**Metric actually plotted [C]**

* `plot_comparison_{4k,8k}.py` takes the **last `reserve` value** in the log: `memory_reserved` after the 4th optimizer step.
* A log with fewer than 10 `reserve` lines is drawn as OOM.
* The paper's stated metric ("memory immediately following the forward pass") is printed but not plotted.

**Allocator [C]**

* `expandable_segments:True` is set by every memory script.

**Jenga Llama MLP [C]**

* The memory script path uses `PrunedLlamaMLPFunction` (`prune_ratio 0.8`).
* Its backward keeps 20% of the intermediate columns.

**Jenga loss [C]**

* Jenga computes the LM loss in 2048-token chunks under checkpointing (the "segment" technique) and divides by N.
* The LoRA and LongLoRA models materialise full fp32 logits.

**Predictor [C]**

* *Llama*: `PrunableAttnPredictorInfer` (bias=True, dim 128, 32 heads) is loaded from `checkpoints/predictor` by a non-strict copy loop.
* *OPT*: **no predictor is loaded**. The predictor keeps its `_init_weights` normal(init_std) values drawn after seed 42, so **OPT Jenga runs with a random predictor**.

**Repetitions [C]**

* One process, 4 steps. There is **no 10-trial loop** anywhere in the repo.

### 1.2 Step time (paper Fig. 13)

The entry point is `scripts/end2end-time/*.sh`, which runs `time_profile.py`. The data path and settings are the same as for memory, except for the following.

* **Timing [C]**: CUDA events around forward, backward and the optimizer step, printed per step. `plot_comparison_a40.py` uses the **last** `total time`, which is a single step: step 4.
* **MLP [C]**: the time scripts set `config.time=True`, which **turns Jenga's MLP pruning off** (dense MLP). So the memory and time numbers come from two different Jenga variants.
* **Allocator [C]**: `expandable_segments` is commented out in the Llama base and LongLoRA time scripts but set in the Llama Jenga time script. This is an allocator difference between the methods being compared.
* **Gradient checkpointing [C]**: an optional 3rd argument, default False.

### 1.3 Perplexity (paper Table 7)

The entry point is `scripts/end2end-ppl/*.sh`, which runs `src/experiment/end2end/accuracy/ppl.py`.

**Model [C]**

* Dense `modeling_llama_base`, `get_llama_baseline`, `set_RoPE(seq_len)`, bf16.
* Special-token resize (pad, cls, sep, `[INST]`, `[/INST]`).
* `PeftModel.from_pretrained` with an fp16 kwarg.
* Seed 2.

**Data [C]**

* `dataset/PPL/test_pg19.bin`, uint16 Llama tokens.
* Windows of `seq_len` start every `sliding_window=10240` tokens, and the last start is popped.
* At 8K, 2048 tokens between windows are never scored.
* PPL = `2.71828 ** mean(window loss)`.
* The released adapters are at `checkpoints/peft_model/rp/{8..16}k/{lora,jenga}`.

**What the PPL numbers measure [C]**

* Evaluation is always dense. Jenga matters only through the adapter it was fine-tuned with.

**How the adapters were trained [A]**

* No script in the repo produces the released adapters. `trainer.train()` appears only in the profiling trainers.
* By the paper's wording ("following the setup from LongLoRA"), they were presumably trained with LongLoRA's recipe on RedPajama. Steps, length and seed are unknown.

### 1.4 Predictor training (ablation only, not part of this reproduction)

**Entry point [C]**

`scripts/ablation-predictor/llama_rp.sh` runs `jenga/trainer/predictor_trainer.py::DynamicPruningPredictorTrainer`.

**Model and training [C]**

* The training class `PrunableAttnPredictor` has `bias=False`.
* The model is loaded in bf16, and the predictor inherits that dtype.
* Gradient checkpointing is on.

**Pruning schedule [C]**

* Pruning runs when `global_step > 0 and global_step % 100 == 0 and global_step < 620`.
* Thresholds start at 0.8 and drop by 0.05 per round.
* The guard is `forward_steps < step_count_threshold`.

**Released checkpoint [C]**

* `predictor.pth` has 384 tensors (192 weights + 192 biases) and about 34.4M parameters.
* So it was **not** produced by the bias-free training class as shipped [C]. Which code produced it is unknown [A].

**Our verification**

* See `docs/PREDICTOR_TRAINING_ISSUES.md`.

### 1.5 Previous implementation (Dec 2026 bundle)

**Benchmarks [C]**

* Memory and time ran the authors' scripts at 4096 and 8192.
* Step time was reported as the mean of 9 steps.
* Memory came from the authors' log parse.

**Fine-tuning (`blythe/tools/finetune_llama.py`) [C]**

* Data: **RedPajama** (`n_train_docs 5000`), HF Trainer `RandomSampler`, 400 steps at 8192.
* `config.time` was **not** set, so Jenga's MLP pruning was **on** during fine-tuning.
* Special-token resize was used, and predictor loading was verified.

**Previous results**

* "Adaptive" PPL was 6.288 against 6.452 for fixed.
* These are previous outputs. **None are reused here.** They are listed only to explain the audit.

**Previous claim that we corrected [C]**

* The previous docs said the `flash_block.py` `HEAD_DIM=128` fix was "needed for every OPT Jenga run".
* `flash_block` is used only by the `train_predictor` models; its use in `modeling_opt` is commented out. The fix is irrelevant to OPT Jenga memory and time.

**Predictor training [C]**

* The previous predictor training ran at 4K. The authors' predictor was trained at 16K, per `llama_rp.sh`.
* The `JENGA_PRED_FIX` and `JENGA_HEADW_LR` variants were changes to the predictor-training code. See the predictor document.

## 2. Comparison table (Section 6 against released code, previous implementation and this framework)

| Item | Paper | Released repo | Previous impl. | Deviation | This framework: preserve / correct |
|---|---|---|---|---|---|
| Fine-tuning data | RedPajama, LongLoRA setup | no fine-tuning script [C] | RedPajama, 5000 docs | adapters' recipe unknown [A] | PubMed fine-tuning is new (Stage 5). Released adapters are used as-is. |
| Benchmark inputs | not stated | RedPajama first 1000 docs, 4 shards, real text [C] | same (authors' scripts) | none | **Preserve** (verbatim job + controlled job on identical chunks). |
| Memory metric | "immediately following the forward pass" | plot uses last reserved after step 4 [C] | authors' parse | **paper ≠ code** | Report **all three**: after-forward allocated (paper), peak allocated, reserved. The authors' plotted value is kept in verbatim mode. |
| Repetitions | "averaged over 10 repeated trials" | 1 run × 4 steps, last step [C] | 1 run, 9 steps | **paper ≠ code** | **Correct**: 10 independent processes (3 in pilot), each 2 warm-up + 3 measured steps, randomised method order. |
| Timing | time per fine-tuning step | CUDA events, step 4 only [C] | mean of 9 steps | single-step noise | **Correct**: CUDA events + synchronised wall time, warm-up excluded and reported. The original stays in verbatim mode. |
| Allocator | not stated | `expandable_segments` inconsistent in time scripts [C] | same | unfair between methods | **Correct**: the same setting for all methods (controlled mode). **Preserve** in verbatim mode. |
| Jenga MLP | 2D sparsity is an *extension* | on in memory scripts, off in time scripts [C] | on in fine-tuning | two variants | **Preserve both**, labelled (`jenga_mlp_mode`). |
| Loss computation | segment technique | Jenga chunked, baselines full logits [C] | same | part of Jenga's claimed saving | **Preserve** (it is the authors' method). Documented. |
| OPT predictor | trained predictors | **random init**, nothing loaded [C] | same, undocumented | results are not from a trained predictor | **Preserve** for reproduction but **label** every OPT Jenga run `upstream-random-init` with a hash. A flag is required to run it. |
| Recomputation | excluded unless stated | off [C] | on in fine-tuning | none | Off in benchmarks. On in fine-tuning (needed to fit 8K), and those numbers are reported separately. |
| Precision | BF16 + FP32 mixed | bf16 weights + autocast [C] | same | none | Preserve. |
| PPL protocol | PG19, Proof-pile, 8K–16K | stride 10240, last window popped, 2.71828^loss [C] | 2M-token subset | 2048 unscored tokens per window at 8K | **Preserve** (authors' `evaluate()` is called unchanged). Both PPL formulas are reported. 2M subset by default, full optional. |
| PG19 values | Table 7: 8K LoRA 6.95, Jenga 7.11 | — | 2M subset: 5.830 / 5.964 (previous, not reused) | subset ≠ full | Re-measure fresh. Report the subset and (optional) the full set separately. |
| Predictor (Llama) | trained per model | Infer class with biases, non-strict copy loop [C] | verified | silent partial loads possible | **Correct**: strict loading (all 384 tensors, shapes, equality check), SHA-256 pinned, frozen, hash before and after fine-tuning. |
| Retention (Llama) | fixed threshold | layers 0–14 all blocks, 15–30 `int(n·0.4)`, 31 dense [C] | same + Adaptive | — | **Preserve**. Policies plug in only through a 1-line hook (core patch). `fixed` = the authors' code path. |
| Seeds | not stated | 42 (bench), 2 (PPL) [C] | 42 | — | Preserve. Fine-tuning seeds 42, 1, 123. |
| Hardware | A800 80 GB (memory), A800 + A40 (time) | — | L40 48 GB | GPU differs | All numbers are labelled L40. LoRA and LongLoRA at 8K may OOM on 48 GB [A, previous observation]. |

## 3. Confirmed versus assumed (summary)

**Confirmed by code**

* The data paths, settings, repetition structure, plotted metrics, MLP and allocator differences above.
* OPT uses a random predictor.
* The released predictor has 384 tensors including biases.
* PPL stride and formula.
* No adapter-training script is released.

**Assumed**

* Released adapters follow LongLoRA's fine-tuning recipe on RedPajama.
* The paper's "10 trials" were run with a harness that was not released.
* On a 48 GB L40, dense LoRA fits 400-step fine-tuning at 8192 **only with gradient checkpointing**. The smoke job tests this, and the 4096 fallback exists for the case where it does not fit.

## 4. Compatibility fixes applied to the authors' code

The only change is `upstream/patches/core/0001-selection-policy-hook.patch`.

* It adds `src/jenga/selection_hook.py`.
* It replaces the block-count expression at `modeling_llama.py:541` with a call whose **default returns exactly `int(n_blocks * config.sparse)`**.
* With no policy installed, behaviour is bit-identical. `tests/test_jenga_integration_cpu.py` checks the kept-block counts.

The predictor-training corrections are a **separate optional patch** and are refused at run time by every experiment in this framework (`verify_upstream(forbid_pred_fix=True)`).
