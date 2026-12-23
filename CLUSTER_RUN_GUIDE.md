# Cluster run guide (Slurm, NVIDIA L40 48 GB)

Version 2.4 (see docs/CHANGES.md). This is the guide that was followed on Blythe for every result in `results/`. GPU-time figures below are the estimates made before the runs; measured times are in `results/job_records/`.

## 1. What you need on the cluster

| Item | Where it comes from | Size (approx.) | `cluster.env` variable |
|---|---|---|---|
| this repository (source ZIP) | `jenga-sls-source-v2.zip` (contains one top-level folder `jenga-sls-repro/`) | < 1 MB | — |
| authors' code, pinned commit + core patch | `setup/02_prepare_upstream.sh` (git clone) | 50 MB | `JENGA_AE_DIR` |
| Llama-2-7b-hf | Hugging Face (gated; access needed) or the previous project's copy | 13 GB | `LLAMA2_PATH` |
| OPT-1.3B | Hugging Face `facebook/opt-1.3b` or previous copy | 2.6 GB | `OPT13_PATH` |
| authors' predictor | `predictor.zip` from the authors' README link | 140 MB | `PREDICTOR_DIR` |
| authors' adapters | `peft_model.zip` (`rp/8k … 16k/{lora,jenga}`) | ~0.5 GB | `RELEASED_ADAPTERS` |
| authors' datasets | `dataset.zip` (`RedPajama-Data-1T-Sample/`, `PPL/test_pg19.bin`) | several GB | `AUTHORS_DATASET_DIR` |
| PubMed (parquet) | `scripts/download_pubmed.py` | ~1–2 GB | under `DATA_ROOT/raw/pubmed` |
| Python environment | `setup/01_create_env.sh` | ~8 GB | `VENV_DIR` |

The previous project already holds the checkpoints and the dataset on the cluster. You can point `CKPT_DIR` and `AUTHORS_DATASET_DIR` at those folders; they are only read. Do **not** point `JENGA_AE_DIR` at the previous project's modified source tree. `setup/02` makes a clean checkout, and every job refuses a modified tree.

**Disk estimate (new files only)**

| What | Size |
|---|---|
| environment | ~8 GB |
| PubMed raw | ~2 GB |
| token artefacts | < 0.5 GB |
| run directories | < 1 GB without adapters |
| 12 adapters | ~0.5 GB |
| **total** | **~15 GB** |

Add the model weights if you download them again.

## 2. Transfer

Copy the ZIP to the cluster, for example with `scp jenga-sls-source-v2.zip <login-node>:<project-share>/`.

The ZIP already contains one top-level folder, `jenga-sls-repro/`, so unzip it directly in the project share. **Do not** add `-d jenga-sls-repro`, which would create `jenga-sls-repro/jenga-sls-repro/`.

```bash
cd <project-share>
unzip jenga-sls-source-v2.zip            # creates <project-share>/jenga-sls-repro/
cd jenga-sls-repro                       # the repository root: every command below runs from here
cp configs/cluster.env.example configs/cluster.env   # then edit every line marked EDIT
```

`configs/cluster.env` is the **only** place with your own paths, modules, partition names, account and per-job resources. It is excluded from source ZIPs.

**Modules.** Every script and job loads **both** `PYTHON_MODULE` and `CUDA_MODULE` (default `CUDA/12.1.1`, matching torch's cu121 build). The CUDA module is needed because `peft` imports `bitsandbytes` 0.41.1, and its CUDA library needs the system CUDA 12 libraries. This is the failure the previous project hit in its first smoke test.

If a module, the virtual environment or the output directories cannot be set up, the script stops at once with `FATAL[env]: …` and exit code 2. If the software stack is unusable, it stops with `FATAL[preflight]: …` and exit code 4. Examples of an unusable stack:

* the torch CUDA version does not match the CUDA module;
* no GPU is visible;
* flash-attn or bitsandbytes cannot be imported.

**Resources.** Every job's resources come from `cluster.env`:

* GPU jobs: `SLURM_GPU_MEM` (default `60G`) and `SLURM_GPU_CPUS` (default `10`). These are the values of the previous project's successful Blythe jobs.
* CPU data preparation: `SLURM_CPU_MEM` (`64G`) and `SLURM_CPU_CPUS` (`16`).

No job needs more than that: there is no CPU offload, data-loader workers are 0, and at most one 13.5 GB bf16 model is held in host memory. To override one job, put the options after `--`, which take precedence:

```bash
slurm/sub.sh 31_s5_finetune.sbatch CONFIG=lora -- --mem=80G --time=14:00:00
```

## 3. One-time setup (login node; network needed)

```bash
bash setup/01_create_env.sh          # ~15 min: venv, torch 2.1.2+cu121, flash-attn 2.6.3, pinned libs; ends with a preflight
bash setup/02_prepare_upstream.sh    # clone + checkout 23764a6 + core patch + pip install -e + exact verification
# authors' files (skip if CKPT_DIR / AUTHORS_DATASET_DIR point to the previous project's copies):
#   unzip predictor.zip and peft_model.zip into $CKPT_DIR, dataset.zip into $(dirname $AUTHORS_DATASET_DIR)
source setup/env.sh                  # cluster.env + modules + venv in your login shell
python scripts/download_pubmed.py --out $DATA_ROOT/raw/pubmed --config section   # resolves + records the SHA
python scripts/verify_checkpoints.py --predictor $PREDICTOR_DIR \
       --adapters $RELEASED_ADAPTERS/8k/lora $RELEASED_ADAPTERS/8k/jenga --pin   # writes configs/pinned_checkpoints.json ONCE
slurm/sub.sh 02_cpu_checks_cpu.sbatch   # CPU checks on a CPU node (or: bash setup/03_cpu_checks.sh)
```

**Upstream verification.** It is strict. `JENGA_AE_DIR` must be a git checkout at exactly commit `23764a675c8a…`. Below `src/`, `scripts/` and `setup.py`, the only permitted differences are the two files written by the core patch, and both must match the expected SHA-256. Anything else is refused by every experiment, including:

* another commit;
* an edited or extra file;
* a git-ignored file;
* the optional predictor-training patch.

**Expected checkpoint check result**

* predictor: 384 tensors, of which 192 are biases.
* about 34.4 M parameters.
* SHA-256 values are printed and pinned.

**CPU checks** (`setup/03_cpu_checks.sh`) run upstream verification, preflight, pytest, checkpoint verification, data validation (once data exist) and shell syntax.

* They exit 1 if any required check fails.
* Each check's complete output is kept in `$RESULTS_ROOT/cpu_checks/<timestamp>/<check>.log`, and `SUMMARY.txt` lists PASS / FAIL / SKIP.
* Before data preparation, data validation shows `SKIP`. That is expected.

The GPU partition does not need internet access: every job runs offline.

## 4. Submission order and dependencies

All submissions go through `slurm/submit_all.sh`. It **only prints** the commands unless you add `--submit`. Run it from the repository root.

```bash
slurm/submit_all.sh data              # print
slurm/submit_all.sh data --submit     # 00 CPU prep -> 02 CPU checks (afterok) -> 01 GPU smoke (afterok)
# ... STOP: return the logs (docs/operator/WARWICK_INSTRUCTIONS.md) and wait for the go-ahead ...
MODE=pilot slurm/submit_all.sh orig   --submit    # Stage 2, 3 trials
MODE=pilot slurm/submit_all.sh pubmed --submit    # Stage 4, 3 trials
MODE=pilot slurm/submit_all.sh ft     --submit    # Stage 5, seed 42: calibrate -> matched; lora/fixed/adaptive; PPL (afterany)
# review pilot -> then MODE=full (10 trials; seeds 42 1 123). Full mode re-runs everything as new runs;
# pilot runs are kept and are simply not selected into the final tables.
```

Dependency graph:

```
download_pubmed (login) ─► 00_prep_data_cpu ─► 02_cpu_checks_cpu ─► 01_smoke_gpu ─► [logs returned, go-ahead]
   ├─► 10_s2_verbatim ×4, 11_bench(redpajama) ×8, 12_s2_ppl_pg19           (independent)
   ├─► 11_bench(pubmed) ×4 (+4 OPT optional), 20_s4_ppl_released_pubmed    (independent)
   └─► 30_s5_calibrate ─► 31_s5_finetune jenga-matched (per seed)
       31_s5_finetune lora / jenga-fixed / jenga-adaptive (per seed, independent)
       all 31_* ─(afterany)─► 32_s5_ppl_finetuned (only completed runs are evaluated)
```

**How runs are linked between jobs.** Runs are always identified by the **exact** Slurm job ID stored in their manifest and experiment ID, plus their exact name. Never "the latest directory".

* The smoke job evaluates only the Adaptive adapter it trained itself.
* `31` with `CALIB_JOB=<id>` uses the single completed calibration run of that job at the same length.
* `32` with `FT_JOBS=<id>:<id>:…` uses one completed run per fine-tuning job. A job without one is reported as a failure, and the others are still evaluated.

Single jobs can be submitted by hand:

```bash
slurm/sub.sh 11_bench.sbatch DATASET=pubmed PURPOSE=memory FAMILY=llama LEN=8192 TRIALS=10
slurm/sub.sh 31_s5_finetune.sbatch CONFIG=jenga-matched SEED=42 CALIB_RUN=$RUNS_ROOT/s5_calibration/<id>
slurm/sub.sh 32_s5_ppl_finetuned.sbatch SELECT=selections/s5_ft_seed42.txt
```

**8192 fallback.** The smoke job prints `8192 fine-tuning decision: dense LoRA smoke status = …`. If that status is `oom`, run the whole of Stage 5 at 4096:

```bash
SEQ=4096 MODE=pilot slurm/submit_all.sh ft --submit
```

This covers calibration, all configurations and PPL. Every run records the fallback note.

## 5. GPU-time estimates (L40)

| Phase | Jobs | Pilot (3 trials / 1 seed) | Full (10 trials / 3 seeds) |
|---|---|---|---|
| smoke | 1 | ~1 h | — |
| Stage 2 verbatim (Llama + OPT, memory + time) | 4 | ~1.7 h | ~5.5 h |
| Stage 2 controlled RedPajama bench | 8 | ~1.7 h | ~5.5 h |
| Stage 2 PG19 PPL (released, 8K) | 1 | ~0.5 h | ~0.5 h |
| Stage 4 PubMed bench (Llama) | 4 | ~1.2 h | ~4 h |
| Stage 4 cross-domain PPL | 1 | ~0.5 h | ~0.5 h |
| Stage 5 calibration | 1 | ~0.3 h | ~0.3 h |
| Stage 5 fine-tuning (4 configs) | 4 / 12 | ~3.2 h | ~9.6 h |
| Stage 5 PPL of fine-tuned adapters | 1 | ~0.7 h | ~2 h |
| **Total** | | **~11 GPU-h** | **~28 GPU-h** |

Optional extras:

* OPT on PubMed: +0.5 h (pilot) or +1.5 h (full).
* Extra PG19 lengths or full PG19: up to +3 h.

**Basis for the estimates**

* Each benchmark process costs model load (about 1–2 min for Llama) plus 5 steps.
* Fine-tuning is about 3.75 s per step at 8K with checkpointing (previous Jenga run), so roughly 25–35 min per run. Dense LoRA is slower.
* PPL is about 10 min per evaluation on 2M tokens.

**CPU data preparation.** About 2–4 CPU-hours: tokenizing all three PubMed splits twice, for the statistics.

## 6. Exit codes, failure recovery

| Exit code | Meaning |
|---|---|
| 0 | every process completed (benchmarks: plus OOMs that are an expected outcome, listed as `oom`) |
| 1 | at least one process **failed** (implementation, data or environment problem), or an OOM where none is acceptable (PPL, calibration), or a selection was empty or unusable |
| 2 | configuration problem before anything ran: `cluster.env`, module, venv, missing input, unresolvable calibration run |
| 3 | benchmark plan failed or had the wrong number of commands; list_runs expectation not met |
| 4 | preflight failed: software stack or GPU unusable; nothing was run |
| 5 | the job ran nothing |
| 86 | `31_s5_finetune`: out of memory (see the 8192 fallback) |

Inside a job, each experiment process exits with:

* 0 when it completes;
* **86** on out-of-memory (CUDA OOM or `CUBLAS_STATUS_ALLOC_FAILED`);
* 1 on any other error.

The job counts the outcomes and prints a table at the end (`job summary: ok=… expected-oom=… failed=…`). The same table is saved as `$LOG_ROOT/outcomes_<job>_<pid>.tsv`.

**Failed, OOM and interrupted runs**

* Each process writes its own run directory, with status `running` → `completed` / `failed` / `oom`.
* One failure never stops the remaining trials of a job.
* A job killed by Slurm (time limit, node failure) leaves `status.json` at `running`. Such runs are excluded from every table.

**Re-running**

* Re-submit the same job. It creates **new** run directories, so nothing is overwritten.
* Select the replacement run IDs in the selection file.
* `python scripts/list_runs.py <stage> --slurm_job <id>` shows the status and error of that job's runs.

**Data preparation**

* Artefacts are write-once, so a re-run skips finished ones.
* A half-written artefact fails its checksum in `validate_data.py`. Move it aside (do not delete) and re-run.

**Specific failures**

* **Slurm controller down:** wait and re-submit. No state is lost.
* **`FATAL[env]` or `FATAL[preflight]`:** fix `cluster.env` or the modules, then re-submit.

## 7. Checking the smoke test

```bash
J=<smoke job id>
tail -60 $LOG_ROOT/smoke-gpu-$J.out          # job summary table + 8192 decision
for st in smoke_bench smoke_ppl smoke_calibration s5_smoke; do python scripts/list_runs.py $st --slurm_job $J; done
cat $RUNS_ROOT/smoke_checkpoints/checkpoints_$J.json | head -40
```

**Expected**

* The job exits 0.
* `failed=0`. LoRA and LongLoRA benchmarks may appear as `oom` (expected on 48 GB without recomputation), and so may LoRA fine-tuning at 8192.
* Jenga 8192 runs report retention:
  * fixed: 51 of 128 blocks in layers 15–30;
  * adaptive: between 25 and 102 blocks.
* The predictor is unchanged after the fine-tune smoke.
* The PPL smoke gives a finite loss with 11 windows. The adapter PPL is computed on the Adaptive adapter of **this** job.

## 8. Aggregation and results ZIP (login node, CPU)

```bash
python scripts/list_runs.py s4_bench_pubmed --completed --slurm_job <jobid> > selections/s4_mem_llama_8192.txt
# edit the selection file if needed (comments with #), then:
python scripts/aggregate.py --kind bench --select selections/s4_mem_llama_8192.txt --out $RESULTS_ROOT/tables/s4_mem_llama_8192
python scripts/aggregate.py --kind ppl --select selections/s2_ppl.txt --out $RESULTS_ROOT/tables/s2_ppl
python scripts/aggregate.py --kind calibration --select selections/s5_calib.txt --out $RESULTS_ROOT/tables/s5_calib
python scripts/aggregate.py --kind finetune --select selections/s5_ft.txt --ppl_select selections/s5_ppl.txt \
       --out $RESULTS_ROOT/tables/s5_finetune
python scripts/collect_results.py --out $RESULTS_ROOT/results_$(date +%Y%m%d_%H%M).zip \
   --stages s2_upstream_verbatim s2_bench_redpajama s2_ppl_released_pg19 s4_bench_pubmed s4_ppl_released_pubmed \
            s5_calibration s5_finetune_pubmed s5_ppl_finetuned_pubmed \
   --results $RESULTS_ROOT/tables --slurm_logs $LOG_ROOT --data_reports $DATA_ROOT
```

**`aggregate.py` behaviour**

* It refuses incompatible runs, for example a different source hash, GPU, software version or predictor SHA.
* It never overwrites an output directory.

**Results ZIP**

* It contains manifests, status, metrics, step CSVs, retention CSVs, raw logs, data reports and tables.
* Adapters and any file over 20 MB stay on the cluster. They are listed with their SHA-256 in `COLLECTION_MANIFEST.json`.

## 9. Expected outputs

**Run directories**

```
$RUNS_ROOT/<stage>/<stage>__<name>__<UTC time>__<slurm job>__<4 hex>/
    manifest.json   code identity (git commit / source hash, authors' src hash, patch hashes), software, GPU,
                    Slurm, dataset artefact identity + checksums, model / predictor / adapter hashes, full config
    status.json     running | completed | failed | oom  (+ error, duration)
    raw.log         full stdout+stderr
    metrics.json    final metrics
    steps.csv / retention.csv / train_loss.json / adapter/  (where applicable)
```

**Data artefacts**

```
$DATA_ROOT/pubmed/<tag>/      pubmed_*.{json,tokens.bin,docs.npy,chunks.npy}, pubmed_split_stats.json,
                              prep_composition.json, PREP_REPORT.md
$DATA_ROOT/redpajama/<tag>/   redpajama_bench_L{4096,8192}.*
$DATA_ROOT/pg19/llama2/       pg19_test_first{2000000,122880}.*
```

**Tables**

```
$RESULTS_ROOT/tables/<name>/  summary.json, *.csv, SUMMARY.md
```
