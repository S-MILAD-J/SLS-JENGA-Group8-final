# Jenga reproduction on Blythe -- quick start

Full beginner guide (what every line does, what to compare):
https://claude.ai/artifact/Xt4DUS2SUvoH61q9tSWgWQ

1. Request Llama-2 access on Hugging Face (can take a day) and make a READ token.
2. Mac:    rsync -avz ~/Downloads/blythe/ blythe:~/sls/blythe/
3. Blythe: module avail Python                  -> put a 3.10/3.11 name into config.sh (PYTHON_MODULE)
           sinfo -o "%P %D %c %m %G %l"          -> find the L40 partition, then:
           sed -i 's/CHANGE_ME_GPU_PARTITION/<partition>/' ~/sls/blythe/jobs/*.sbatch
4. Blythe: bash ~/sls/blythe/00_setup.sh            (login node, ~15 min)
           bash ~/sls/Jenga-AE/blythe/01_download.sh (login node, 15-60 min)
5. Blythe: cd ~/sls/Jenga-AE
           sbatch blythe/jobs/01_smoke_test.sbatch   # wait until it works
           sbatch blythe/jobs/02_memory_opt13b.sbatch
           sbatch blythe/jobs/03_memory_llama2.sbatch
           sbatch blythe/jobs/04_step_time.sbatch
           sbatch blythe/jobs/05_finetune_ppl_opt13b.sbatch
           sbatch blythe/jobs/06_ppl_llama2_pg19_optional.sbatch
6. Watch:  squeue -u $USER ; tail -f blythe/slurm_logs/<job>_<id>.log
7. Results: blythe/results/  (python blythe/tools/summarize.py all)
