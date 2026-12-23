# Proposed experiments: GPU time, priority, dependencies

Nothing here has been run. GPU hours are **estimates** (L40), derived from the previous project's job durations. The machine-readable version is `configs/experiments.json`.

**Priorities**

* **P0**: prerequisite.
* **P1**: required by the assignment.
* **P2**: strengthens a required result.
* **P3**: optional.

| ID | Stage | What | Job | Pilot GPU-h | Full GPU-h | Prio | Depends on |
|---|---|---|---|---|---|---|---|
| D0 | 3 | Download PubMed parquet, record SHA | login node | 0 | 0 | P0 | — |
| D1 | 3 | Token artefacts (PubMed, RedPajama, PG19; both tokenizers) | 00 (CPU) | 0 | 0 | P0 | D0 |
| CHK | — | CPU checks (upstream, preflight, pytest, checkpoints, data) | 02 (CPU) | 0 | 0 | P0 | D1 |
| SM | all | GPU smoke tests | 01 | 1.0 | — | P0 | CHK |
| S2-V | 2A/B | Authors' memory/time scripts verbatim, Llama + OPT, 4K/8K | 10 ×4 | 1.7 | 5.5 | P1 | SM |
| S2-B | 2A/B | Controlled bench on RedPajama, Llama (P1) + OPT (P2) | 11 ×8 | 1.7 | 5.5 | P1/P2 | SM |
| S2-PPL | 2C | PG19 2M: released LoRA, Jenga, base, 8K | 12 | 0.5 | 0.5 | P1 | SM |
| S2-PPL+ | 2C | Extra lengths 12K/16K or the full PG19 file | 12 | — | ≤3 | P3 | S2-PPL |
| S4-B | 4A/B | PubMed bench, Llama, memory + time, 4K/8K | 11 ×4 | 1.2 | 4.0 | P1 | SM |
| S4-B-opt | 4A/B | PubMed bench, OPT-1.3B | 11 ×4 | 0.5 | 1.5 | P3 | SM |
| S4-PPL | 4C | Released adapters on PubMed test 2M (cross-domain) | 20 | 0.5 | 0.5 | P1 | SM |
| S5-CAL | 5 | Adaptive retention on PubMed validation → matched budget | 30 | 0.3 | 0.3 | P1 | SM |
| S5-LoRA | 5 | Fine-tune dense LoRA, 400 steps, 8K | 31 | 0.8 | 2.4 | P1 | SM |
| S5-Fixed | 5 | Fine-tune Jenga fixed 0.4 | 31 | 0.8 | 2.4 | P1 | SM |
| S5-Adaptive | 5 | Fine-tune Adaptive Jenga (0.9 / 0.2 / 0.8) | 31 | 0.8 | 2.4 | P1 | SM |
| S5-Matched | 5 | Fine-tune Jenga fixed at the matched budget | 31 | 0.8 | 2.4 | P1 | S5-CAL |
| S5-PPL | 5 | PPL of every fine-tuned adapter, PubMed test 2M | 32 | 0.7 | 2.0 | P1 | all S5 fine-tunes |
| | | **Total P0–P2** | | **~11** | **~28** | | |

**Recommended order**

1. D0, D1, CHK, SM.
2. Check the smoke results. This also decides the 8K/4K fine-tuning length.
3. Pilot of S2, S4 and S5 (seed 42), about 11 GPU-h. Many jobs are independent and can run in parallel.
4. Check the pilot variance:
   * if the coefficient of variation is small, the full 10 trials are still run because the protocol requires them;
   * if fine-tuning seeds disagree in sign, all 3 seeds are essential.
5. Run the full mode.

**Not proposed (needs your approval first)**

* Predictor training (any variant, with or without the optional corrections).
* LongBench.
* Proof-pile.
* Lengths above 16K.
