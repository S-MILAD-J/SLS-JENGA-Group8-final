# Blythe: next stage (pilot run of all experiments)

The setup, the data and the smoke test all passed. This stage runs the **pilot**, which covers every experiment with fewer repetitions:

* 3 trials per benchmark;
* fine-tuning with seed 42 only;
* fine-tuning at **8192** tokens, because dense LoRA fitted in the smoke test.

Expected cost is about **11 GPU-hours**, spread over about 24 jobs that may run in parallel.

Use the same v2.1 repository as before, with no changes. **Do not run the full mode yet.** We will check the pilot first.

## 1. Go to the repository (login node)

```bash
cd $REPO
source setup/env.sh            # must finish without "FATAL"
mkdir -p $RESULTS_ROOT/phase2
```

## 2. Preview, then submit, each part once

Each command first **prints** the jobs. Repeat it with `--submit` to submit them, and keep the job IDs it prints.

```bash
MODE=pilot slurm/submit_all.sh orig                      # preview: 13 jobs
MODE=pilot slurm/submit_all.sh orig --submit   2>&1 | tee $RESULTS_ROOT/phase2/submit_orig.log

MODE=pilot slurm/submit_all.sh pubmed                    # preview: 5 jobs
MODE=pilot slurm/submit_all.sh pubmed --submit 2>&1 | tee $RESULTS_ROOT/phase2/submit_pubmed.log

MODE=pilot SEQ=8192 slurm/submit_all.sh ft               # preview: 6 jobs
MODE=pilot SEQ=8192 slurm/submit_all.sh ft --submit 2>&1 | tee $RESULTS_ROOT/phase2/submit_ft.log
```

What each part does:

* **orig** (about 4 GPU-h): the authors' original scripts, the controlled memory and time benchmark (Llama-2-7B and OPT-1.3B, 4096 and 8192), and PG19 perplexity of the authors' adapters.
* **pubmed** (about 2 GPU-h): the same benchmark on PubMed, and the authors' adapters evaluated on PubMed.
* **ft** (about 4–5 GPU-h): calibration, then 4 fine-tuning runs (LoRA, Jenga fixed, Jenga adaptive, Jenga matched), then perplexity of the 4 new adapters.
  * The matched run waits for the calibration job.
  * The perplexity job waits for all 4 fine-tuning jobs.

Submit each part **once**. If a command stops with an error, do not re-run it. Send the log instead.

## 3. Check when everything has finished

```bash
grep -ho "submitted [0-9]*" $RESULTS_ROOT/phase2/submit_*.log | awk '{print $2}' | paste -sd, > $RESULTS_ROOT/phase2/job_ids.txt
sacct -j $(cat $RESULTS_ROOT/phase2/job_ids.txt) -X --format=JobID,JobName%22,State,ExitCode,Elapsed,MaxRSS \
   | tee $RESULTS_ROOT/phase2/sacct.txt
grep -h "job summary" $LOG_ROOT/*.out | tail -30
```

**What "good" looks like**

* Every job is `COMPLETED 0:0`.
* Each job summary says `failed=0`.
* `expected-oom` above 0 is **normal** for LoRA and LongLoRA at 8192 in the benchmark jobs: they do not fit on a 48 GB GPU without recomputation, which is one of the paper's findings.

**If something is not good**

* A `FAILED` job or `failed=1` or more: do **not** retry. Send the logs (step 4).
* A job killed for time (`TIMEOUT`) or memory (`OUT_OF_MEMORY` in the `State` column): do **not** retry. Send the logs.

## 4. Send these back

```bash
cd $REPO && source setup/env.sh
python scripts/collect_results.py --out $RESULTS_ROOT/pilot_results_$(date +%Y%m%d).zip \
   --stages s2_upstream_verbatim s2_bench_redpajama s2_ppl_released_pg19 s4_bench_pubmed s4_ppl_released_pubmed \
            s5_calibration s5_finetune_pubmed s5_ppl_finetuned_pubmed \
   --slurm_logs $LOG_ROOT --data_reports $DATA_ROOT
tar czf $RESULTS_ROOT/pilot_extra_$(date +%Y%m%d).tgz $RESULTS_ROOT/phase2 \
   $(ls -d $RESULTS_ROOT/selections selections 2>/dev/null)
ls -lh $RESULTS_ROOT/pilot_*
```

Send `pilot_results_*.zip` and `pilot_extra_*.tgz`.

* Adapters and weights stay on the cluster (the script leaves them out automatically).
* Do **not** delete anything under `work/`.
* Do **not** submit `MODE=full` until we have looked at the pilot.
