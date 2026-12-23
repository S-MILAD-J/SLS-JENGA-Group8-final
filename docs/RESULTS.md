# Jenga reproduction (clean rebuild): results for the report

All numbers below were measured on Blythe (Warwick SCRTP) between 21 and 22 December 2026 with the clean
framework (v2.1 on the cluster, plus the two patches that make it equal to v2.4). Each table was recomputed from
the raw run files with `scripts/aggregate.py`; the full tables, CSVs and run records are in the
`results/` folder (`results/tables/`, `results/runs/`). Nothing here comes from the runs of 7–12 December.

## 1. Setup

| Item | Value |
|---|---|
| GPU | 1 × NVIDIA L40, 44.42 GiB usable (driver 610.43.02) |
| Software | Python 3.10.8, torch 2.1.2+cu121, transformers 4.45.2, peft 0.13.2, flash-attn 2.6.3 |
| Authors' code | Jenga-AE at commit 23764a6 (`23764a675c8a85ab5af546f4f0ea7c241550b335`), verified at every run |
| Our change to it | one-line selection hook in `modeling_llama.py` + `selection_hook.py` (hashes recorded in every manifest); predictor-training fix **not** applied |
| Predictor | authors' released Llama-2-7B predictor, frozen, loaded strictly with biases; SHA-256 `905a1fdb…7bee`; unchanged after training in all Jenga runs |
| Pruning schedule | unchanged: layers 0–14 dense, 15–30 keep `int(n·sparse)` blocks (51/128 at 8192, sparse 0.4), layer 31 dense |
| Repetitions | benchmarks: 3 trials (pilot); fine-tuning: 3 seeds (42, 1, 123) |

## 2. Stage 2: original reproduction

### 2a. Authors' scripts run verbatim (3 trials)
Memory = the authors' plotted metric (last reserved GiB). Time = mean ms/step, steps 2–4.

| Model | L | Measure | LoRA (base) | LongLoRA | Jenga |
|---|---|---|---|---|---|
| Llama-2-7B | 4096 | memory GiB | 42.04 | OOM | 28.07 |
| Llama-2-7B | 8192 | memory GiB | OOM | OOM | 43.46 |
| Llama-2-7B | 4096 | ms/step | 1241.4 ± 2.6 | OOM | 1108.4 ± 3.9 |
| Llama-2-7B | 8192 | ms/step | OOM | OOM | OOM |
| OPT-1.3B | 4096 | memory GiB | 12.76 | 13.48 | 9.03 |
| OPT-1.3B | 8192 | memory GiB | 23.01 | 24.46 | 15.04 |
| OPT-1.3B | 4096 | ms/step | 280.6 ± 0.1 | 263.1 ± 0.4 | 258.4 ± 0.3 |
| OPT-1.3B | 8192 | ms/step | 680.3 ± 0.4 | 597.4 ± 0.3 | 601.6 ± 0.2 |

Memory was identical in all 3 trials. The 3 LongLoRA 4096 memory runs were logged as "failed" with
`CUBLAS_STATUS_ALLOC_FAILED` at 43.9 GiB reserved; this is out of memory and is reported as OOM. Jenga's time
script uses the dense MLP (`config.time=True`), which is why Jenga 8192 runs out of memory there but not in the
memory script.

### 2b. Controlled benchmark, RedPajama (one training step, no gradient checkpointing, 3 trials)

| purpose | model | L | method | after-forward GiB | peak reserved GiB | ms/step | memory reduction vs LoRA (after-fwd) | speedup vs LoRA |
|---|---|---|---|---|---|---|---|---|
| memory | llama2-7b | 4096 | jenga | 25.01 | 26.18 | 1124.6 ± 2.7 | 33.7% | 1.095× |
| memory | llama2-7b | 4096 | longlora | 39.74 | 41.14 | 1200.3 ± 0.5 | -5.3% | 1.026× |
| memory | llama2-7b | 4096 | lora | 37.74 | 39.13 | 1231.7 ± 2.2 | – | – |
| memory | llama2-7b | 8192 | jenga | 37.34 | 38.80 | 2581.2 ± 2.3 | – | – |
| memory | opt-1.3b | 4096 | jenga | 7.73 | 9.03 | 252.9 ± 0.4 | 26.0% | 1.080× |
| memory | opt-1.3b | 4096 | longlora | 11.19 | 12.12 | 254.3 ± 0.4 | -7.2% | 1.074× |
| memory | opt-1.3b | 4096 | lora | 10.44 | 11.37 | 273.2 ± 0.5 | – | – |
| memory | opt-1.3b | 8192 | jenga | 12.90 | 14.33 | 604.4 ± 0.2 | 29.9% | 1.123× |
| memory | opt-1.3b | 8192 | longlora | 19.89 | 21.72 | 594.1 ± 0.3 | -8.2% | 1.143× |
| memory | opt-1.3b | 8192 | lora | 18.39 | 20.24 | 678.9 ± 1.0 | – | – |
| time | llama2-7b | 4096 | jenga | 31.46 | 32.43 | 1101.0 ± 2.9 | 16.7% | 1.118× |
| time | llama2-7b | 4096 | longlora | 39.74 | 41.14 | 1198.9 ± 1.4 | -5.3% | 1.026× |
| time | llama2-7b | 4096 | lora | 37.74 | 39.13 | 1230.5 ± 2.7 | – | – |
| time | opt-1.3b | 4096 | jenga | 7.73 | 9.03 | 255.0 ± 0.5 | 26.0% | 1.082× |
| time | opt-1.3b | 4096 | longlora | 11.19 | 12.12 | 257.0 ± 0.5 | -7.2% | 1.074× |
| time | opt-1.3b | 4096 | lora | 10.44 | 11.37 | 275.9 ± 0.0 | – | – |
| time | opt-1.3b | 8192 | jenga | 12.90 | 14.33 | 594.3 ± 2.4 | 29.9% | 1.121× |
| time | opt-1.3b | 8192 | longlora | 19.89 | 21.72 | 584.1 ± 0.8 | -8.2% | 1.141× |
| time | opt-1.3b | 8192 | lora | 18.39 | 20.24 | 666.5 ± 1.5 | – | – |
Llama-2-7B at 8192: LoRA and LongLoRA ran out of memory in all trials of both purposes; Jenga ran out of memory in
the time runs only. "memory" rows use Jenga's memory-script MLP (sparse MLP backward), "time" rows its
time-script (dense) MLP. Negative memory reduction means more memory than LoRA.

### 2c. Perplexity of the authors' released adapters (L = 8192, 194 windows, 1.59 M tokens scored)

| Model | PG19 test | PubMed test (cross-domain, Stage 4) |
|---|---|---|
| Llama-2-7B, no adapter | 6.887 | 4.915 |
| Released LoRA 8k | 5.830 | 4.507 |
| Released Jenga 8k | 5.964 | 4.629 |

## 3. Stage 4: PubMed reproduction


### 3a. Controlled benchmark, PubMed (one training step, no gradient checkpointing, 3 trials)

| purpose | model | L | method | after-forward GiB | peak reserved GiB | ms/step | memory reduction vs LoRA (after-fwd) | speedup vs LoRA |
|---|---|---|---|---|---|---|---|---|
| memory | llama2-7b | 4096 | jenga | 25.01 | 26.18 | 1136.2 ± 1.8 | 33.7% | 1.098× |
| memory | llama2-7b | 4096 | longlora | 39.74 | 41.14 | 1214.5 ± 0.7 | -5.3% | 1.027× |
| memory | llama2-7b | 4096 | lora | 37.74 | 39.13 | 1247.7 ± 3.5 | – | – |
| memory | llama2-7b | 8192 | jenga | 37.34 | 38.80 | 2593.3 ± 5.4 | – | – |
| time | llama2-7b | 4096 | jenga | 31.46 | 32.43 | 1102.7 ± 1.9 | 16.7% | 1.117× |
| time | llama2-7b | 4096 | longlora | 39.74 | 41.14 | 1200.6 ± 1.5 | -5.3% | 1.025× |
| time | llama2-7b | 4096 | lora | 37.74 | 39.13 | 1231.2 ± 1.0 | – | – |

Llama-2-7B only (OPT was not part of Stage 4). At 8192 the same OOM pattern as RedPajama. Released-adapter PPL on
PubMed: table 2c.

## 4. Stage 5: PubMed fine-tuning (final, dense-MLP Jenga)

Llama-2-7B, L = 8192, 400 steps, lr 2e-5, LoRA r8/α16 on q/k/v/o, bf16, gradient checkpointing. Jenga attention
block sparsity with the released predictor; MLP dense (time-script variant), see section 5 for why.
Matched-budget baseline: fixed sparsity calibrated to the adaptive policy's mean retention on PubMed training data
(adaptive retention 0.4425 ± 0.0057 → 57 of 128 blocks, sparse 0.449). Within each seed all four configurations
share the LoRA initialisation, sample order and training data (checked by hash).

### 4a. PubMed test perplexity (dense evaluation, L = 8192, 2 M tokens)

| Config | Blocks kept, layers 15–30 | seed 42 | seed 1 | seed 123 | mean ± sd |
|---|---|---|---|---|---|
| Base, no adapter | – | | | | 4.915 |
| LoRA | 100% | 4.3508 | 4.3507 | 4.3523 | 4.351 ± 0.001 |
| Jenga adaptive (coverage 0.9, min 0.2, max 0.8) | 44.0% (mean) | 4.7303 | 4.7692 | 4.7204 | 4.740 ± 0.026 |
| Jenga fixed, matched budget | 44.5% | 4.8526 | 4.8587 | 4.8074 | 4.840 ± 0.028 |
| Jenga fixed 0.4 | 39.8% | 4.9483 | 4.9708 | 4.8772 | 4.932 ± 0.049 |

### 4b. Paired differences (same seed, n = 3, 95% t-interval)

| Comparison | Mean ΔPPL | 95% CI |
|---|---|---|
| Adaptive − matched fixed | −0.100 | [−0.149, −0.051] |
| Adaptive − fixed 0.4 | −0.192 | [−0.271, −0.114] |
| Matched fixed − fixed 0.4 | −0.093 | [−0.145, −0.040] |
| Adaptive − LoRA | +0.389 | [+0.323, +0.454] |
| Matched fixed − LoRA | +0.488 | [+0.416, +0.560] |
| Fixed 0.4 − LoRA | +0.581 | [+0.457, +0.705] |

### 4c. Training cost (mean over 3 seeds; gradient checkpointing on)

| Config | s/step | Peak reserved GiB | Loss, last 50 steps |
|---|---|---|---|
| LoRA | 4.27 | 18.97 | 1.362 |
| Jenga adaptive | 3.79 | 16.87 | 1.564 |
| Jenga matched | 3.78 | 16.83 | 1.592 |
| Jenga fixed 0.4 | 3.65 | 16.87 | 1.614 |

## 5. MLP-variant ablation (seed 42)

The pilot fine-tuned Jenga with the memory-script MLP (exact forward, backward through the top 20% of
intermediate columns; the paper's "Extension 1"). Jenga fixed then ended *worse* than the untuned model.
Repeating with the dense MLP:

| Config (seed 42) | Sparse MLP (pilot) | Dense MLP (diagnostic) | Dense MLP (final run) |
|---|---|---|---|
| Jenga fixed 0.4 | 5.142 | 4.965 | 4.948 |
| Jenga adaptive | 4.834 | 4.710 | 4.730 |
| Jenga matched | 5.030 | – | 4.853 |
| LoRA (unaffected) | 4.3507 | – | 4.3508 |

Peak memory (16.7–16.9 GiB) and step time (3.6–3.9 s) were the same with both MLP variants at this setting. The
dense-MLP repeat at seed 42 differs by about 0.02 between two runs, a measure of run-to-run noise.

## 6. Reliability

- Benchmarks: 3 trials each. Memory was identical across trials; time varied by under 0.5% (sd ≤ 5 ms at 4096).
- Fine-tuning: 3 seeds; LoRA PPL sd 0.001, Jenga sd 0.026–0.049. The ranking adaptive < matched < fixed held in
  every seed.
- Run-to-run repeatability: LoRA seed 42 gave 4.3507 (pilot) and 4.3508 (final).

## 7. Constraints and limitations

- One L40 (44.4 GiB): no Llama-2-7B 8192 result for LoRA or LongLoRA in any benchmark, and no Llama 8192 timing
  at all, because every method including Jenga's dense-MLP time path ran out of memory. Fine-tuning at 8192 fits
  only with gradient checkpointing.
- 3 benchmark trials instead of the planned 10; 3 fine-tuning seeds; 400 steps.
- The final Jenga fine-tuning uses the dense MLP (decision on 22 Dec, after the ablation in section 5).
- Fine-tuned adapters were evaluated on PubMed only (no PG19 PPL of them).
- Predictor-training issues (F1–F3 confirmed, F4 disproven) were verified in code and CPU tests only
  (`PREDICTOR_TRAINING_ISSUES.md`); the optional fix was not run on GPU, so all results use the authors' behaviour.
