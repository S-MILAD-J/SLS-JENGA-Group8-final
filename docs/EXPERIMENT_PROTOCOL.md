# Experiment protocol

This protocol fixes every measurement rule **before** any GPU run. It has three logically separate parts. They never share a results table.

| Part | What | Stages (run-directory names) |
|---|---|---|
| **R1: original reproduction** | the paper's key findings with the authors' inputs and adapters | `s2_upstream_verbatim`, `s2_bench_redpajama`, `s2_ppl_released_pg19` |
| **R2: PubMed reproduction** | the same measurements on a new dataset, plus PubMed fine-tuning | `s4_bench_pubmed`, `s4_ppl_released_pubmed`, `s5_*` (LoRA, Jenga fixed) |
| **E: Adaptive extension** | the selection policy (Adaptive) and its matched-budget control | `s5_*` (jenga-adaptive, jenga-fixed-matched), `s6_*` |

Bug fixes are a fourth category:

* the predictor-training corrections, which are optional, never used here, and documented in `docs/PREDICTOR_TRAINING_ISSUES.md`;
* the compatibility hook, documented in `docs/AUDIT.md` §4.

They are never reported as improvements.

## 1. Fixed components

**Code**

* The authors' repo at commit `23764a6…`, plus only `upstream/patches/core/0001-selection-policy-hook.patch`.
* `verify_upstream()` records the commit, the patch hashes and a SHA-256 of `src/`, and refuses modified trees.

**Llama predictor**

* The authors' released `checkpoints/predictor`. One file pair is used for every Jenga run (fixed, gradual, linear, adaptive, matched).
* It is loaded strictly: 384 tensors (192 weights, 192 biases) and all shapes are checked, then equality is verified after the copy.
* It is pinned by SHA-256 in `configs/pinned_checkpoints.json`, frozen, and hashed before and after every fine-tuning run.
* It is never retrained or modified.

**OPT predictor**

* The authors' code loads none, so it is random init after seed 42.
* Reproduced as-is, labelled `upstream-random-init` with a state hash. `--allow_random_opt_predictor` is required.
* A missing Llama predictor is a hard error. It is never silently replaced.

**Released adapters**

* `checkpoints/peft_model/rp/<N>k/{lora,jenga}`, verified tensor by tensor after `PeftModel.from_pretrained`.
* These results are always labelled `released`. Newly trained adapters are labelled `finetuned`.

**Pruning schedule and architecture**

* Unchanged. The schedule matters only to predictor training, which is not run.

## 2. Data

**PubMed: `ccdv/pubmed-summarization`, config `section`**

* Downloaded once from the Hub's parquet conversion. The branch is resolved to a commit SHA, recorded in `SOURCE.json`, with file SHA-256s.
* Fields: `article` only. `abstract` is ignored, and the task is causal language modelling.
* **Official splits only.** Train is used for fine-tuning and benchmark inputs, validation for calibration, test for perplexity.
* Exact duplicates of normalised article text are removed:
  * test or validation duplicates are removed from train;
  * test duplicates are removed from validation;
  * the counts are reported.

**Tokenization**

* Each model's own tokenizer. Llama tokens are never used for OPT.
* The tokenizer files are hashed into every artefact.

**Sequence construction (as the authors build benchmark inputs)**

* Documents are concatenated as `[BOS] d1 [EOS] d2 [EOS] …` and cut into consecutive `L`-token chunks.
* The trailing partial chunk is **dropped**. The authors pad it; we do not use padded chunks, so every chunk has `L` real tokens.
* `prep_composition.json` reports how many chunks contain one document longer than `L` and how many are concatenations, as a fraction of tokens from single long documents versus concatenated ones.

**Subsets (deterministic, seed 1234; artefacts are write-once with checksums)**

| Artefact | Split | Size | Use |
|---|---|---|---|
| `pubmed_train_ft_L{8192,4096}` | train | 400 chunks | fine-tuning (same 400 chunks for every config and seed) |
| `pubmed_train_bench_L{4096,8192}` | train, docs disjoint from ft | 60 chunks | memory / timing (10 trials × 5 steps + spare) |
| `pubmed_val_calib_L{8192,4096}` | validation | 64 chunks | Adaptive calibration only |
| `pubmed_test_ppl_2M` | test | exactly 2,000,000 tokens | all PubMed PPL |

**Split statistics** (`pubmed_split_stats.json`), computed over all documents per split, per tokenizer:

* documents and tokens;
* length percentiles;
* share of documents above 4096 and above 8192 tokens;
* tokenizer identity and version.

**RedPajama benchmark inputs.** The authors' pipeline: local sample, first 1000 docs, 4 contiguous shards, `eos.join`, full `L` chunks only.

**PG19.** The first 2,000,000 tokens of the authors' `test_pg19.bin` by default. The full file is optional.

**Offline use.** After preparation, all jobs run offline (`HF_*_OFFLINE=1`). Every run records the checksum of its input artefact.

## 3. Memory and step-time benchmarks

Two modes are always kept apart.

### Verbatim mode (`s2_upstream_verbatim`)

The authors' `.sh` scripts run unmodified: RedPajama, 4 steps, their allocator settings. We parse:

* the authors' plotted value (last `reserve`);
* the paper's metric (after-forward allocated, every step);
* step totals (last step, as plotted, and the mean of steps 2–4).

### Controlled mode (`s2_bench_redpajama`, `s4_bench_pubmed`) with `scripts/bench_step.py`

**Process and inputs**

* One process per (trial, method).
* Trial `t` uses chunks `[5t, 5t+5)` for **every** method, so all methods see identical tokens.

**Steps**

* 2 warm-up steps, excluded and reported, then 3 measured steps.
* The optimizer state exists after step 1, so measured steps include it, as the authors' step-4 numbers do.

**Trials**

* 10 trials (pilot: 3).
* Method order is randomised per trial, balanced over permutations with a fixed seed (`plan_bench.py`).
* All methods of a trial run in the same job on the same GPU.

**Model setup**

* The same model construction as the authors' scripts (`jrepro/models.py`): config flags, LoRA targets, special tokens, LongLoRA ratio, Jenga `pool_size 64` and `sparse 0.4`.
* Jenga MLP mode follows the authors' script for each purpose:
  * memory → pruned MLP;
  * time → dense MLP.
* Both are recorded, and either can be forced.

**Optimizer and schedule**

* AdamW: lr 2e-5, betas (0.9, 0.95), eps 1e-8, weight decay 0.
* `constant_with_warmup` (20), grad clip 1.0, bf16 autocast.
* No gradient checkpointing (the paper excludes recomputation).

**Allocator.** `expandable_segments:True` for **all** methods, because the authors set it inconsistently.

**Memory: where counters are reset and what is read**

* `reset_peak_memory_stats()` is called before forward, before backward and before the optimizer step.
* `alloc_after_forward`: `memory_allocated()` right after the forward pass. This is **the paper's metric** and the headline number.
* `peak_alloc_{forward,backward,optimizer}` and `peak_alloc_step`: their maximum.
* `reserved_after_step`: the authors' plotted quantity.
* `peak_reserved`: since the last reset. `empty_cache()` is never called, so reserved memory does not shrink within a step.

**Timing**

* CUDA events around forward, backward, clip and optimizer.
* `authors_total_ms` = fwd + bwd + opt, which is the authors' definition.
* `wall_ms` = host time between two `synchronize()` calls.
* Tokenization happens in preparation, not in the timed region. Model loading and initialisation are outside it.
* Throughput = L / wall time.

**OOM**

* An OOM marks that run `oom` and keeps it.
* **No memory reduction or speedup is ever computed against a method that ran out of memory.** `aggregate.py` drops the ratio for the whole group if any LoRA trial is OOM.

## 4. Perplexity

**Pipeline**

* `scripts/eval_ppl.py` imports the authors' `ppl.py` and calls its `evaluate()` unchanged.
* The model is built exactly as `ppl.main()` builds it: dense model, `set_RoPE(L)`, special-token resize, PEFT adapter, seed 2.

**Windows and metrics**

* The stride is 10240 as in the authors' script, so 2048 tokens are skipped per window at 8K. This is documented, and a different stride is labelled a deviation.
* We report the authors' `2.71828^loss`, the exact `exp(loss)`, the number of windows and the tokens scored.

**Comparability**

* All released and fine-tuned adapters at one length are evaluated on the **same** artefact (checksum) with the same pipeline.
* A no-adapter base row is included as a reference.
* Released adapters on PubMed are labelled **cross-domain**: they were fine-tuned on RedPajama.

## 5. PubMed fine-tuning (Stage 5)

**Fixed settings**

* Llama-2-7B, seq 8192, 400 steps, batch 1, grad-accum 1.
* lr 2e-5, warmup 20, `constant_with_warmup`, AdamW betas 0.9/0.95, weight decay 0, clip 1.0.
* LoRA r 8, alpha 16, dropout 0 on q, k, v, o.
* bf16, gradient checkpointing.

These match the previous implementation's `finetune_llama.py` and the authors' script arguments [C], except two points:

* **Data**: PubMed instead of RedPajama.
* **Sampler**: a seeded permutation of 400 fixed chunks instead of `RandomSampler` over 5000 docs.

| Config | Selection | Notes |
|---|---|---|
| `lora` | dense | baseline |
| `jenga-fixed` | authors' rule, `sparse 0.4` | R2 reproduction |
| `jenga-adaptive` | coverage 0.9, min 0.2, max 0.8 of blocks, layers 15–30 | E |
| `jenga-fixed-matched` | authors' rule with `sparse` set so that `int(n·sparse)` equals Adaptive's mean kept blocks on the **validation** calibration subset | E control |

**Pairing per seed**

* The same 400 chunks and the same order (permutation seeded by the run seed; hash recorded).
* The same LoRA initialisation: re-seeded before `get_peft_model`, hash recorded and checked by `aggregate.py`.
* The same token budget (400 × L).

**Seeds.** 42, then 1 and 123 when GPU time allows.

**Fallback.** If the LoRA smoke test at 8192 does not fit on the L40, **all** configurations use 4096. This includes calibration at 4096, and the reason is recorded in every run.

**Jenga MLP during fine-tuning.** The memory-script variant (pruned MLP), as in the previous implementation. See ambiguity A4.

**Outputs.** Each adapter is saved in its run directory (`adapter/`) and is never overwritten. Metrics include:

* loss curve;
* step times (first 5 excluded from the mean);
* peak memory **under gradient checkpointing**, kept separate from the benchmark numbers;
* predictor hash before and after;
* retention statistics.

**Evaluation.** Every adapter goes through the same dense PPL pipeline on `pubmed_test_ppl_2M`. PG19 2M is optional.

## 6. Retention instrumentation

`RetentionRecorder` hooks the single block-count call. It records `(step, layer, kept, n_blocks, policy-bound flag)`.

**Gradient checkpointing**

* With checkpointing, Jenga's forward runs again during backward. The recorder keeps the **first** call per (step, layer) and counts duplicates and mismatches. Recomputation is never double-counted.

**Overhead**

* The recorder stores Python ints that are already computed. It adds **no** CUDA synchronisation of its own.
* The Adaptive policy itself needs one host sync per pruned layer, to turn the coverage count into an integer `k`. This is a real cost of the policy, so it is included in Adaptive's step time. The fixed rule needs none.
* Benchmarks are run without the recorder unless `RETENTION=1`.

**Summary statistics**

* mean, min and max retention;
* per-layer means;
* per-input mean and SD;
* histogram;
* fraction of (step, layer) pairs at the min or max bound;
* block counts.

## 7. Statistics and reporting

**Per cell**

* the individual values, n, mean, **sample** SD (n−1), min and max;
* a 95% t-interval only if n ≥ 3.

**Comparisons**

* Memory reduction and speedup are computed **per trial**, paired with LoRA of the same trial and inputs, then summarised the same way.
* Fine-tuning differences are paired by seed.

**Claims**

* With fewer than 3 seeds, results are reported as "single-seed observation".
* No hypothesis test is run unless n ≥ 3 paired seeds, and then only as a t-interval of the paired difference. No significance claim is made from insufficient evidence.

**Labelling.** Every number is labelled with GPU (L40), mode (verbatim or controlled), dataset, length and n.

**Selection.** Tables are built only by `aggregate.py` from an explicit selection file.

* Only completed runs are included. Excluded runs are listed with their status.
* Compatibility (source hash, commit, GPU, software, predictor SHA, input checksum) is enforced.

## 8. Ambiguous design decisions and the choices made

| # | Ambiguity | Decision | Why |
|---|---|---|---|
| A1 | PubMed config `section` vs `document` | `section` (default); `document` available via `--config` | Both have the same `article` field per the dataset card. `section` is the card's default. Recorded in every artefact. |
| A2 | Which memory number is "the" result | Headline: after-forward allocated (paper text). Also report peak and reserved, plus the authors' plotted value in verbatim mode. | The paper and code disagree. Showing all of them removes the ambiguity. |
| A3 | Paper's 10 trials vs code's single run | 10 fresh processes × 3 measured steps | Matches the paper's description and gives honest variance. |
| A4 | Jenga MLP pruning in fine-tuning | Memory-script variant (pruned MLP), as in the previous implementation | It is the configuration whose memory the paper reports. The time-script variant can be selected with `--jenga_mlp_mode`. |
| A5 | Same data across seeds? | Same 400 chunks; the seed changes order and LoRA init | Isolates training noise from data-sampling noise and keeps the token budget fixed. |
| A6 | Padded last chunk | Dropped | Padding is not part of any document. All methods see only real tokens. |
| A7 | Matched retention rounding | `sparse = (k+0.5)/n` with `k = round(mean kept blocks)` | `int(n·sparse)` then reproduces exactly `k` blocks, avoiding float truncation. |
| A8 | LoRA at 8192 may not fit | Smoke test decides. If it fails, all configs move to 4096. | Never compare across different lengths. |
| A9 | Stride 10240 at 8K skips tokens | Keep the authors' stride | Reproduction fidelity. A full-coverage stride is a labelled deviation option. |
| A10 | OPT Jenga has no trained predictor | Reproduce as released, labelled, and excluded from any claim about predictor quality | It is how the authors' published OPT numbers were produced. |
| A11 | Cross-split leakage in PubMed | Remove exact text duplicates from train and validation | Test purity. Counts are reported. |
| A12 | Calibration data | Validation split, no adapter, eval mode | Does not use test data or assume RedPajama or PG19 retention carries over. |
