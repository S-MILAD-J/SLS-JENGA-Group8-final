# Results: clean Jenga reproduction (Blythe, 21–22 December 2026)

Every number in the report comes from here, except Tables IV and X (see `previous runs/december-2026-exploratory/`).
Cluster paths are replaced by `$WORK_ROOT`, `$REPO`, `$JENGA_AE_DIR` and `$CLUSTER_HOME`. Model weights,
datasets and trained adapters are not included; the adapters stay on the cluster.

## Layout

| Folder | What |
|---|---|
| `tables/` | One folder per result: `SUMMARY.md` (readable), `*.csv`, `summary.json`. Recomputed from `runs/` with `scripts/aggregate.py` (verbatim table: `tables/s2_upstream_verbatim`) |
| `selections/` | The exact run lists each table was built from (paths relative to `runs/`) |
| `runs/` | One folder per run: `manifest.json` (command, code hashes, software, Slurm job), `status.json`, `metrics.json`, raw log, per-step files |
| `slurm_logs/` | Slurm job outputs and per-job outcome tables |
| `job_records/` | Submission logs, `sacct` outputs and patch logs for the four batches: smoke, pilot, diagnostic, final fine-tuning |
| `data_reports/` | Dataset preparation reports (sources, revisions, token counts, checksums) |

## Which table is which

| Table | Stage | Status |
|---|---|---|
| `s2_upstream_verbatim` | 2: authors' memory/time scripts, verbatim, 3 trials | current |
| `s2_bench_redpajama` | 2: controlled benchmark, RedPajama, 3 trials | current |
| `released_adapters_ppl` | 2 + 4: released adapters, PG19 and PubMed PPL | current |
| `s4_bench_pubmed` | 4: controlled benchmark, PubMed, 3 trials | current |
| `s5_calibration` | 5: matched-budget calibration (pilot and final runs; identical) | current |
| `s5_finetune_final_densemlp` | 5: final fine-tuning, 4 configs × 3 seeds, dense-MLP Jenga | **current, main Stage 5 result** |
| `s5_finetune_diag_densemlp` | 5: dense-MLP diagnostic, seed 42 | current, ablation |
| `s5_finetune_pilot_sparsemlp` | 5: pilot fine-tuning, seed 42, sparse-MLP Jenga | superseded as the main result; kept as the ablation's sparse-MLP arm |

`runs/` also holds the smoke-test runs (`s5_smoke`, `smoke_*`): checks only, not results.

## Batches

| Batch | Slurm jobs | Outcome |
|---|---|---|
| Smoke (after the `BASH_ENV` retry) | 1643530–1643531 | CPU checks 90/90, GPU smoke all OK |
| Pilot: Stages 2, 4, 5 seed 42 | 1643637–1643660 | 23/24 completed; 1643637 = LongLoRA 4096 out of memory (logged as failed) |
| Dense-MLP diagnostic | 1644729 | completed |
| Final fine-tuning, 3 seeds | 1647243–1647256 | 14/14 completed |
