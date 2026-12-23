# Blythe: phase 3 (full benchmarks + one diagnostic fine-tuning job)

Please do the following, in order. In short:

* apply one small patch;
* submit the **full** benchmark runs and **one** diagnostic job;
* **do not** submit the full fine-tuning (`ft`) yet.

Expected cost is about **6 GPU-hours** in total.

## 1. Patch (login node, ~10 s, submits nothing)

Copy `patch_v21_after_pilot.sh` into the repository folder, then:

```bash
cd $REPO
bash patch_v21_after_pilot.sh 2>&1 | tee patch_phase3.log
```

It must print three lines starting with `1.`, `2.` and `3.`, and end with `Nothing was submitted.` If it prints `stop`, do nothing else and send the log.

What it changes:

* The authors' memory script now records LongLoRA's `CUBLAS_STATUS_ALLOC_FAILED` as **out of memory** instead of "failed". This is what made pilot job 1643637 fail.
* It adds the diagnostic job `slurm/41_s5_diag_dense_mlp.sbatch`.

## 2. Submit (login node)

```bash
source setup/env.sh && mkdir -p $RESULTS_ROOT/phase3
MODE=full slurm/submit_all.sh orig                          # preview: 13 jobs
MODE=full slurm/submit_all.sh orig   --submit 2>&1 | tee $RESULTS_ROOT/phase3/submit_orig.log
MODE=full slurm/submit_all.sh pubmed                        # preview: 5 jobs
MODE=full slurm/submit_all.sh pubmed --submit 2>&1 | tee $RESULTS_ROOT/phase3/submit_pubmed.log
echo "submitted $(slurm/sub.sh 41_s5_diag_dense_mlp.sbatch): diag" | tee $RESULTS_ROOT/phase3/submit_diag.log
```

Rough timings:

* **orig + pubmed**: 10 trials each, about 5 GPU-h.
* **diag**: 2 fine-tuning runs plus perplexity, about 1.2 GPU-h.

**Do not** run `MODE=full ... ft`.

## 3. Check when everything has finished

```bash
grep -ho "submitted [0-9]*" $RESULTS_ROOT/phase3/submit_*.log | awk '{print $2}' | paste -sd, > $RESULTS_ROOT/phase3/job_ids.txt
sacct -j $(cat $RESULTS_ROOT/phase3/job_ids.txt) -X --format=JobID,JobName%22,State,ExitCode,Elapsed,MaxRSS \
   | tee $RESULTS_ROOT/phase3/sacct.txt
grep -h "job summary" $LOG_ROOT/*.out | tail -25
```

**Good** means all 19 jobs are `COMPLETED 0:0` and every summary says `failed=0`.

`expected-oom` lines are **normal**. They are expected for:

* Llama-2-7B at 8192: LoRA and LongLoRA always, and Jenga in the *time* runs;
* LongLoRA at 4096 in the authors' own scripts.

If anything failed, do not retry. Send the logs.

## 4. Send back

```bash
python scripts/collect_results.py --out $RESULTS_ROOT/phase3_results_$(date +%Y%m%d).zip \
   --stages s2_upstream_verbatim s2_bench_redpajama s2_ppl_released_pg19 s4_bench_pubmed s4_ppl_released_pubmed \
            s5_diag_densemlp s5_diag_densemlp_ppl \
   --slurm_logs $LOG_ROOT --data_reports $DATA_ROOT
tar czf $RESULTS_ROOT/phase3_extra_$(date +%Y%m%d).tgz $RESULTS_ROOT/phase3 patch_phase3.log
```

Send both files.

* Pilot runs stay where they are; they will not be mixed in, because the tables use explicit run lists.
* Do not delete anything.
