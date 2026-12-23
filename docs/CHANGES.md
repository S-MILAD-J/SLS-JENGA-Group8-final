# Changes in v2 (deployment and reproducibility fixes)

The scientific methodology is unchanged. Selection policies, predictor handling, datasets, subsets, hyperparameters, metrics and statistics are all identical to v1.

| # | Issue found in review | Fix | Where | Regression test |
|---|---|---|---|---|
| 1 | Guide unzipped into an extra folder | `unzip jenga-sls-source-v2.zip` creates `jenga-sls-repro/`; `cd jenga-sls-repro` | `CLUSTER_RUN_GUIDE.md` §2, `WARWICK_INSTRUCTIONS.md` | — |
| 2 | CUDA module loaded only with `NEED_CUDA_MODULE` (bitsandbytes 0.41.1 needs CUDA libs) | New `setup/env.sh`, used by every setup script and job. It always loads `PYTHON_MODULE` **and** `CUDA_MODULE`, then checks the venv exists and starts and that its Python version matches. Failure: `FATAL[env]`, exit 2. New `scripts/preflight.py` checks torch's CUDA build against the CUDA module (major mismatch is an error), plus imports, GPU, flash-attn and bitsandbytes. Failure: `FATAL[preflight]`, exit 4, before anything runs. | `setup/env.sh`, `slurm/common.sh`, `scripts/preflight.py`, `setup/01` | `test_env_loads_cuda_module_and_creates_fresh_directories`, `test_env_fails_clearly_when_cuda_module_cannot_be_loaded`, `test_env_fails_clearly_without_venv_or_with_placeholder`, `test_env_fails_on_python_version_mismatch` |
| 3 | `03_cpu_checks.sh` could exit 0 after failures | Each required check is recorded PASS / FAIL with its full log in `$RESULTS_ROOT/cpu_checks/<time>/`, plus `SUMMARY.txt`. Any FAIL gives exit 1. Data validation is SKIP only when no data exist yet. New CPU job `02_cpu_checks_cpu.sbatch`. | `setup/03_cpu_checks.sh`, `slurm/02_cpu_checks_cpu.sbatch` | `test_cpu_checks_fail_when_pytest_or_checkpoints_fail` |
| 4 | Output directories might not exist | `env.sh` creates `RUNS_ROOT`, `DATA_ROOT`, `RESULTS_ROOT`, `LOG_ROOT` and `selections/` and checks they are writable. `sub.sh` creates `LOG_ROOT` before `sbatch`. `verify_checkpoints.py`, `collect_results.py` and `make_source_zip.py` create parent directories. The smoke checkpoint report goes to `$RUNS_ROOT/smoke_checkpoints/`. | same | `test_checkpoint_report_into_fresh_directory`, fresh `WORK_ROOT` in every shell test |
| 5 | Smoke job used `ls -dt … \| head -1`; `list_runs --slurm_job` matched substrings | `list_runs.py` matches the job ID **exactly**, against both the manifest's `SLURM_JOB_ID` and the job component of the experiment ID. New options: `--name` (exact) and `--expect_one` / `--expect_some` (exit 3). The smoke job evaluates only `jenga-adaptive-L8192-seed42` of **its own** job. Calibration (`CALIB_JOB`) and fine-tuned adapters (`FT_JOBS`) are resolved the same way. `32` also checks status, seq_len and a saved adapter for every selected run. | `scripts/list_runs.py`, `slurm/01`, `31`, `32` | `test_list_runs_matches_job_ids_exactly` (job 123 vs 1234/9123, failed runs, duplicates), `test_list_runs_missing_stage`, `test_slurm_jobs_never_pick_latest_directory` |
| 6 | `verify_upstream` recorded `commit_matches` but did not enforce it | Now required: a git checkout at exactly `23764a6…`. Every modified, untracked **or git-ignored** file below `src/`, `scripts/` and `setup.py` must be one of the two core-patch files, and those must match pinned SHA-256s. The optional predictor patch is accepted only with `allow_optional_patch=True` **and** `forbid_pred_fix=False`, which no experiment script uses. `setup/02` runs the verification. | `jrepro/upstream.py`, `setup/02` | `test_expected_patched_file_hashes_rederive`, `test_upstream_accepts_core_patch_and_pristine_for_verbatim`, `test_upstream_rejects_modifications` (7 cases), `test_optional_patch_is_isolated` |
| 7 | Empty or failed steps could end as a successful job; OOM indistinguishable from bugs | Experiment processes exit **86** on OOM (CUDA OOM or `CUBLAS_STATUS_ALLOC_FAILED`) and 1 on other errors (`jrepro.runlog.run_main`). Jobs record each process as `ok`, `oom` (only where expected: benchmarks, smoke), `OOM-FAIL` or `FAILED`, then print and save a table. The job fails on any failure, and exits 5 if nothing ran. A failed or mismatched benchmark plan gives exit 3. A missing input or `PUBMED_RAW` gives exit 2. A missing or empty selection or an unusable run makes the job fail. Checkpoint-verification failure counts as a failure. | `slurm/common.sh`, all jobs, `jrepro/runlog.py`, entry points of 5 scripts | `test_common_*` (4), `test_run_main_exit_codes` (3), `test_bench_job_fails_on_missing_input_and_on_failed_preflight`, `test_ppl_job_fails_on_missing_or_empty_selection`, `test_matched_finetune_fails_without_unique_calibration`, `test_prep_job_fails_without_downloaded_pubmed` |
| 8 | Up to 128 GB requested | `#SBATCH --mem/--cpus` removed from jobs. `sub.sh` takes `SLURM_GPU_MEM` / `SLURM_GPU_CPUS` (default **60G / 10**, as in the previous successful Blythe jobs) and `SLURM_CPU_MEM` / `SLURM_CPU_CPUS` (64G / 16, data preparation) from `cluster.env`. Overrides go after `--`. | `slurm/sub.sh`, `configs/cluster.env.example` | `test_sub_sh_uses_configured_resources`, `test_sub_sh_rejects_bad_input`, `test_no_job_hardcodes_memory_or_cpus` |
| 9 | Command lines and argument names | Every `scripts/*.py` call in jobs, setup scripts and docs is checked against that script's argparse options (more than 100 flags). | — | `test_documented_and_job_commands_use_existing_arguments` |

**Other changes**

* `submit_all.sh data` now chains prep → CPU checks → smoke and stops there.
* `WARWICK_INSTRUCTIONS.md` is new.
* `configs/experiments.json` and `docs/EXPERIMENT_PLAN.md` list the CPU-check job.

**Why 60 GB is enough (reasoning, not measured).** A Llama-2-7B checkpoint is about 13.5 GB in bf16. `from_pretrained` loads it shard by shard, and no job offloads to CPU or uses data-loader workers. Raise `SLURM_GPU_MEM` only if Slurm reports an out-of-memory kill (`sacct … MaxRSS`).

## v2.2 (21 Dec 2026): fix after the first Blythe data phase

**What happened.** Job 1642194 (CPU checks) failed with 2 of 90 tests failing. Because of that, the smoke job 1642195 never started.

* Every real check passed: upstream, preflight, checkpoints, data validation and shell syntax.
* The two failures were in the **test harness**, not in the package.

**Cause.** Blythe exports `BASH_ENV=/usr/share/lmod/lmod/init/bash`. Every non-interactive `bash` therefore defines the real Lmod `module` function at startup, and that function shadows the fake `module` that the tests put on `PATH`.

**Fix.** `tests/shell_env.py` removes `BASH_ENV`, `ENV`, exported shell functions (`BASH_FUNC_*`) and Lmod variables from the environment of the simulated cluster. A new regression test, `test_fake_module_wins_over_site_lmod`, simulates Blythe's `BASH_ENV` and the exported function.

No code outside `tests/` changed.

## v2.3 (21 Dec 2026): after the pilot

The pilot is summarised in the 21 Dec pilot notes. These changes follow from it:

* **`scripts/run_upstream_verbatim.py`.** The authors' scripts can fail with `CUBLAS_STATUS_ALLOC_FAILED` when the GPU is full. The runner now records that as `oom`, not `failed`. Pilot job 1643637 (LongLoRA, 4096, memory) failed because of this.
* **New `slurm/41_s5_diag_dense_mlp.sbatch`.** This is a diagnostic. It repeats the Jenga fixed and adaptive PubMed fine-tuning with the time-script variant (dense MLP, exact MLP gradients) and evaluates both adapters the same way. Everything else is held identical: data, order, seed, LoRA init, predictor and policy.
  * Reason: in the pilot, the memory-script Jenga-fixed adapter had a higher dense PPL than the base model (5.142 against 4.916).
  * Its output goes to its own stages, `s5_diag_densemlp` and `s5_diag_densemlp_ppl`.
* **`patch_v21_after_pilot.sh`.** Applies both changes to an existing v2.1 tree. It checks the exact text before editing anything, and it can be run more than once safely.

## v2.4 (22 Dec): dense-MLP variant for Stage 5 fine-tuning

The dense-MLP diagnostic (job 41, Blythe job 1644729, seed 42) gave PubMed PPL 4.965 for Jenga fixed and 4.710 for
Jenga adaptive, against 5.142 and 4.834 with the memory-script (sparse-backward) MLP, at the same peak memory and
step time. This version adds an option to run all of Stage 5 with the dense-MLP Jenga variant. No default changed.

- `slurm/42_s5_finetune_densemlp.sbatch`: same as 31, plus `--jenga_mlp_mode time-script` and stage
  `s5_finetune_pubmed_densemlp`.
- `slurm/43_s5_ppl_finetuned_densemlp.sbatch`: same as 32, reading stage `s5_finetune_pubmed_densemlp` and writing
  `s5_ppl_finetuned_pubmed_densemlp`.
- `slurm/submit_all.sh ft`: `MLP=sparse` (default, jobs 31/32) or `MLP=dense` (jobs 42/43).
- `scripts/aggregate.py`: flags a seed whose Jenga runs mix MLP variants.
- `configs/experiments.json`: entries S5-FT-DENSEMLP and S5-PPL-DENSEMLP.
- Tests: dry run of `MLP=dense`, rejection of an unknown `MLP`, and the mixed-variant check.
- For a v2.1 copy: `patch_v21_densemlp.sh` makes the same changes in place (tested on a v2.3 copy, twice).
