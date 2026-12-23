import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel

from opt_common import build_opt

p = argparse.ArgumentParser()
p.add_argument("--model_path", default="checkpoints/opt-1.3b")
p.add_argument("--adapter", default=None, help="folder with adapter_model.safetensors (omit = no fine-tune)")
p.add_argument("--data", required=True, help="uint16 token file from prepare_pg19_opt.py")
p.add_argument("--seq_len", type=int, default=4096)
p.add_argument("--max_tokens", type=int, default=2_000_000)
p.add_argument("--name", required=True)
p.add_argument("--out", required=True, help="results are appended to this .jsonl file")
a = p.parse_args()

model, _ = build_opt(a.model_path, "lora", a.seq_len)
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter)
model = model.cuda().eval()

data = np.memmap(a.data, dtype=np.uint16, mode="r")[: a.max_tokens]
n_win = (len(data) - 1) // a.seq_len
nll_sum = torch.zeros(a.seq_len - 1, dtype=torch.float64)
with torch.no_grad():
    for w in range(n_win):
        x = torch.from_numpy(data[w * a.seq_len:(w + 1) * a.seq_len].astype(np.int64))[None].cuda()
        logits = model(input_ids=x).logits[0, :-1].float()
        nll = F.cross_entropy(logits, x[0, 1:], reduction="none")
        nll_sum += nll.double().cpu()
        if w % 50 == 0:
            print(f"  window {w + 1}/{n_win}  running PPL {math.exp(nll_sum.sum().item() / ((w + 1) * (a.seq_len - 1))):.3f}", flush=True)

per_pos = nll_sum / n_win
res = {
    "name": a.name, "adapter": a.adapter, "seq_len": a.seq_len,
    "windows": n_win, "tokens": n_win * a.seq_len,
    "ppl": math.exp(per_pos.mean().item()),
    "ppl_pos_lt_2048": math.exp(per_pos[:2047].mean().item()),
    "ppl_pos_ge_2048": math.exp(per_pos[2047:].mean().item()),
}
print(json.dumps(res, indent=2))
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
