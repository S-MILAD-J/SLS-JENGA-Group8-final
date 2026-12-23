#!/bin/bash
set -o pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
module purge; module load "$PYTHON_MODULE"
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"

echo "== 1. Log in to Hugging Face (needed for Llama-2, which is a gated model)"
echo "   Paste a READ token from https://huggingface.co/settings/tokens"
echo "   (your account must already be approved on https://huggingface.co/meta-llama/Llama-2-7b-hf)"
python -c "from huggingface_hub import HfApi; HfApi().whoami()" >/dev/null 2>&1 || huggingface-cli login

echo "== 2. OPT-1.3B  (about 2.6 GB, not gated)"
huggingface-cli download facebook/opt-1.3b \
    --include "*.json" "*.txt" "pytorch_model.bin" \
    --local-dir checkpoints/opt-1.3b

echo "== 3. Llama-2-7B  (about 13.5 GB, gated)"
huggingface-cli download meta-llama/Llama-2-7b-hf \
    --include "*.json" "*.safetensors" "tokenizer.model" \
    --local-dir checkpoints/llama2

echo "== 4. Jenga predictor weights + authors' fine-tuned adapters (Tsinghua cloud)"
SHARE="https://cloud.tsinghua.edu.cn/d/28b9517c6b13484c8911/files/?p=%2F"
wget -c -O checkpoints/predictor.zip  "${SHARE}predictor.zip&dl=1"
wget -c -O checkpoints/peft_model.zip "${SHARE}peft_model.zip&dl=1"
(cd checkpoints && unzip -oq predictor.zip && unzip -oq peft_model.zip)

echo "== 5. Datasets: RedPajama sample (training data) + PG19 / Proof-Pile bins (Tsinghua cloud)"
wget -c -O dataset.zip "https://cloud.tsinghua.edu.cn/f/cf0998a504394dd5b368/?dl=1"
unzip -oq dataset.zip

echo "== 6. PG19 test books from Hugging Face, tokenised for OPT (for job 05)"
python blythe/tools/prepare_pg19_opt.py --n_books 20 --out blythe/data/pg19_test_opt.bin

echo "== 7. A 2M-token slice of the authors' PG19 file, for the Llama-2 check (job 06)"
python blythe/tools/make_subset_bin.py dataset/PPL/test_pg19.bin blythe/data/test_pg19_2M.bin --tokens 2000000

echo
echo "== Check: these must all exist"
for p in checkpoints/opt-1.3b/config.json checkpoints/llama2/config.json \
         checkpoints/predictor/predictor.pth checkpoints/predictor/pruned_config.pth \
         checkpoints/peft_model/rp/8k/jenga checkpoints/peft_model/rp/8k/lora \
         dataset/RedPajama-Data-1T-Sample dataset/PPL/test_pg19.bin \
         blythe/data/pg19_test_opt.bin blythe/data/test_pg19_2M.bin; do
  if [[ -e "$p" ]]; then echo "  OK       $p"; else echo "  MISSING  $p"; fi
done
echo "If something is MISSING, see 'Fixing downloads' in the guide (the zips sometimes unpack one folder deeper)."
