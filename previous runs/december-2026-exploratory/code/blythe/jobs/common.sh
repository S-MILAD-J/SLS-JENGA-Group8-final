source "$SLURM_SUBMIT_DIR/blythe/config.sh"
module purge
module load "$PYTHON_MODULE"
module load CUDA/12.1.1
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"

echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch sees', torch.cuda.device_count(), 'GPU(s):', torch.cuda.get_device_name(0))"
export CUDA_VISIBLE_DEVICES=0
mkdir -p logs/end2end/memory logs/end2end/time logs/end2end/accuracy blythe/results

suffix_of () { case "$1" in base) echo "-baseline";; llora) echo "-llora";; *) echo "";; esac; }
family_of () { [[ "$1" == llama* ]] && echo llama || echo opt; }

run_mem () {
  local method=$1 model=$2 len=$3
  local err="logs/end2end/memory/${model}-${len}-${GPU_TAG}$(suffix_of $method).err"
  echo "[$(date +%T)] MEMORY  model=$model  seq=$len  method=$method"
  if bash "scripts/end2end-memory/$(family_of $model)-${method}.sh" "$model" "$len" "$GPU_TAG" 2> "$err"; then
    echo "           finished OK"
  else
    if grep -qiE "out of memory|CUBLAS_STATUS_ALLOC_FAILED" "$err"; then echo "           OUT OF MEMORY on this GPU (this is a result, not a bug)";
    else echo "           FAILED - read $err"; fi
  fi
}

run_time () {
  local method=$1 model=$2 len=$3 tag=$4
  local err="logs/end2end/time/${model}-${len}-${tag}$(suffix_of $method).err"
  echo "[$(date +%T)] TIME    model=$model  seq=$len  method=$method  tag=$tag"
  if bash "scripts/end2end-time/$(family_of $model)-${method}.sh" "$model" "$len" False "$tag" 2> "$err"; then
    echo "           finished OK"
  else
    if grep -qiE "out of memory|CUBLAS_STATUS_ALLOC_FAILED" "$err"; then echo "           OUT OF MEMORY on this GPU";
    else echo "           FAILED - read $err"; fi
  fi
}
