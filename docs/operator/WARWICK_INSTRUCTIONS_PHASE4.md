# Phase 4: full Stage 5 fine-tuning (seeds 42, 1, 123), dense-MLP Jenga

Do this on Blythe, in the same v2.1 repository you used for the diagnostic. Nothing here deletes or overwrites
earlier runs, logs or adapters: the new runs go to new stage folders.

## 1. Patch (edits files only, submits nothing)
Copy `patch_v21_densemlp.sh` into the repository root, then:

    cd <repository root>
    bash patch_v21_densemlp.sh 2>&1 | tee patch_densemlp.log

It must end with `3. syntax OK; dry run lists 12 dense-MLP fine-tuning jobs. Nothing was submitted.`
If it prints `FATAL`, stop and send `patch_densemlp.log`.

## 2. Preview, then submit

    MODE=full SEEDS="42 1 123" SEQ=8192 MLP=dense slurm/submit_all.sh ft

Check the preview shows: the line `# Jenga MLP variant: dense`, 1 calibration job (30), 12 fine-tuning jobs
(`42_s5_finetune_densemlp.sbatch`: lora, jenga-fixed, jenga-adaptive, jenga-matched for each of seeds 42, 1, 123),
and 1 PPL job (`43_s5_ppl_finetuned_densemlp.sbatch`, with `afterany`). No 31 or 32 jobs. Then:

    MODE=full SEEDS="42 1 123" SEQ=8192 MLP=dense slurm/submit_all.sh ft --submit 2>&1 | tee submit_ft_densemlp.txt

Seed 42 is run again on purpose: its Jenga runs must use the same MLP variant as seeds 1 and 123, and rerunning
LoRA seed 42 also checks that it reproduces the pilot (PPL 4.351). About 6 to 7 GPU-hours in total.

## 3. When every job has finished

    sacct -j <all job ids, comma-separated> --format=JobID,JobName%28,State,ExitCode,Elapsed > sacct_ft_densemlp.txt
    python scripts/collect_results.py --out $RESULTS_ROOT/phase4_results_$(date +%Y%m%d).zip \
       --stages s5_calibration s5_finetune_pubmed_densemlp s5_ppl_finetuned_pubmed_densemlp \
       --slurm_logs $LOG_ROOT --data_reports $DATA_ROOT

If a job failed, do not retry it; just include its log. Send back: the results ZIP, `submit_ft_densemlp.txt`,
`sacct_ft_densemlp.txt` and `patch_densemlp.log`.

## Do not
- rerun data preparation, the benchmarks, the diagnostic or the pilot runs;
- delete or move any adapter, run folder or log.
