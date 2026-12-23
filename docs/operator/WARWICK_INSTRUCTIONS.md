# Instructions for the GPU operator (Blythe)

This run covers **setup, data preparation, CPU validation and GPU smoke tests only.** Do not submit any other phase. When the steps below are done, send back the files listed in step 7 and wait for the go-ahead.

Expected cost:

* about 1 GPU-hour for the smoke test;
* about 2–4 CPU-hours for data preparation;
* about 15 minutes of interactive setup.

## 1. Unpack (login node)

```bash
cd <project share with ~25 GB free>
unzip jenga-sls-source-v2.zip          # creates ./jenga-sls-repro/  (do NOT add -d)
cd jenga-sls-repro                     # run every command below from this folder
cp configs/cluster.env.example configs/cluster.env
```

## 2. Edit `configs/cluster.env`

Edit only the lines marked `EDIT`:

* `WORK_ROOT`: a folder in the project share.
* `PYTHON_MODULE`: a Python 3.10 or 3.11 module (`module avail Python`).
* `CUDA_MODULE`: keep `CUDA/12.1.1` (`module avail CUDA`). It is loaded by every job.
* `SLURM_GPU_PARTITION`, `SLURM_CPU_PARTITION`, `SLURM_GPU_GRES` and `SLURM_ACCOUNT` (`sinfo -o "%P %G"`).
* Optional: `CKPT_DIR` and `AUTHORS_DATASET_DIR`, which can point to the previous project's existing `checkpoints/` and `dataset/` folders. They are only read.

Resources default to 60 GB RAM and 10 CPUs per GPU job (`SLURM_GPU_MEM`, `SLURM_GPU_CPUS`).

## 3. Environment and authors' code (login node, needs internet, ~20 min)

```bash
bash setup/01_create_env.sh  2>&1 | tee setup01.log
bash setup/02_prepare_upstream.sh 2>&1 | tee setup02.log
```

Both must end without `FATAL`. `setup02.log` must contain `verified: 23764a675c8a85ab5af546f4f0ea7c241550b335`.

If the checkpoints and datasets are not already on the cluster, download the authors' `predictor.zip`, `peft_model.zip` and `dataset.zip`, plus `meta-llama/Llama-2-7b-hf` and `facebook/opt-1.3b`. Place them as described in CLUSTER_RUN_GUIDE.md §1.

## 4. PubMed download and checkpoint pin (login node, needs internet)

```bash
source setup/env.sh
python scripts/download_pubmed.py --out $DATA_ROOT/raw/pubmed --config section 2>&1 | tee download.log
python scripts/verify_checkpoints.py --predictor $PREDICTOR_DIR \
   --adapters $RELEASED_ADAPTERS/8k/lora $RELEASED_ADAPTERS/8k/jenga --pin 2>&1 | tee checkpoints.log
```

`checkpoints.log` must show `OK predictor … tensors 384 (weights 192, biases 192)`.

## 5. Submit data preparation, CPU checks and smoke test (one command)

```bash
slurm/submit_all.sh data             # prints the 3 commands (dry run)
slurm/submit_all.sh data --submit    # submits: 00 prep (CPU) -> 02 CPU checks (CPU) -> 01 smoke (GPU)
```

Write down the three job IDs it prints. Each job starts only if the previous one succeeded.

## 6. Check

```bash
sacct -j <prep>,<checks>,<smoke> --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
tail -40 $LOG_ROOT/smoke-gpu-<smoke>.out
```

**Success** means:

* all three jobs are `COMPLETED 0:0`;
* the smoke log ends with `failed=0`;
* it prints the line `8192 fine-tuning decision: …`.

The smoke log may list `oom` lines for LoRA or LongLoRA. Those are expected and are **not** errors.

If a job fails, do not retry more than once. Send the logs anyway.

## 7. Return these files

The easiest way is one archive:

```bash
source setup/env.sh
tar czf operator_logs_$(date +%Y%m%d).tgz setup01.log setup02.log download.log checkpoints.log \
   configs/pinned_checkpoints.json $LOG_ROOT $RESULTS_ROOT/cpu_checks $DATA_ROOT/*/*/*.md \
   $DATA_ROOT/*/*/*stats*.json $DATA_ROOT/*/*/prep_composition.json $RUNS_ROOT/smoke_checkpoints
python scripts/collect_results.py --out $RESULTS_ROOT/smoke_results_$(date +%Y%m%d).zip \
   --stages smoke_bench smoke_ppl smoke_calibration s5_smoke --slurm_logs $LOG_ROOT --data_reports $DATA_ROOT
```

Send `operator_logs_*.tgz`, `smoke_results_*.zip` and the `sacct` output from step 6.

Do **not** send model weights, datasets or adapters. Do **not** delete anything under `WORK_ROOT`.

**Do not submit `orig`, `pubmed` or `ft` until you are told to.**
