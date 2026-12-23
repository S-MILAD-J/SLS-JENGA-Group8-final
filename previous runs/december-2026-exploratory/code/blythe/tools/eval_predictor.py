import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn.functional as F

from jenga.models.modeling_llama_train_predictor import LlamaForCausalLM
from jenga.models.predictor import make_infer_predictor
from jenga.novelty import MODES, choose_num_blocks
from jenga.utils.config_utils import get_llama_qk

p = argparse.ArgumentParser()
p.add_argument("--model_path", default="checkpoints/llama2")
p.add_argument("--predictor_path", required=True)
p.add_argument("--name", required=True)
p.add_argument("--data", default="blythe/data/test_pg19_2M.bin")
p.add_argument("--seq_len", type=int, default=4096)
p.add_argument("--n_samples", type=int, default=16)
p.add_argument("--keep", type=float, default=0.4)
p.add_argument("--modes", default=",".join(MODES))
p.add_argument("--out", default="blythe/results/novelty_eval.jsonl")
a = p.parse_args()
modes = [m for m in a.modes.split(",") if m]

config = get_llama_qk(model_name=a.model_path, flash_attention=True, pool_size=64, thresh=a.keep)
orig = getattr(config, "max_position_embeddings", 4096)
if a.seq_len > orig:
    config.rope_scaling = {"type": "linear", "factor": float(math.ceil(a.seq_len / orig))}
config.predictor_layers = torch.load(os.path.join(a.predictor_path, "pruned_config.pth"))["layers"]

model = LlamaForCausalLM.from_pretrained(a.model_path, torch_dtype=torch.bfloat16, config=config)



for i, layer in enumerate(model.model.layers):
    layer.self_attn.predictor = make_infer_predictor(layer.self_attn.predictor, config.predictor_layers[i])
model = model.cuda().eval()
state = torch.load(os.path.join(a.predictor_path, "predictor.pth"), map_location="cpu")
own = model.state_dict()
loaded, skipped = 0, []
for k, v in state.items():
    if k in own and own[k].shape == v.shape:
        own[k].copy_(v); loaded += 1
    else:
        skipped.append(k)
pred_mode = os.environ.get("JENGA_PRED", "base")
print(f"[predictor] JENGA_PRED={pred_mode} loaded {loaded} tensors, skipped {len(skipped)}")
if skipped: print("[predictor] first skipped:", skipped[:5])
if loaded == 0 or skipped:
    raise RuntimeError(f"predictor not loaded completely ({len(skipped)} tensors skipped) - "
                       "wrong --predictor_path or wrong JENGA_PRED? Results would be meaningless.")
n_params = sum(t.numel() for n, t in model.named_parameters() if ".predictor." in n)

data = np.memmap(a.data, dtype=np.uint16, mode="r")
starts = np.linspace(0, len(data) - a.seq_len - 1, a.n_samples).astype(np.int64)
L = config.num_hidden_layers
layers = list(range(15, min(31, L)))
acc = {"recall": 0.0, "loss": 0.0, "oracle": 0.0}
acc_mode = {m: {"kept": 0.0, "coverage": 0.0} for m in modes}
per_layer_kept = {m: [0.0] * L for m in modes}
t0 = time.time()
with torch.no_grad():
    for s in starts:
        x = torch.from_numpy(data[s:s + a.seq_len].astype(np.int64))[None].cuda()
        out = model(input_ids=x, use_cache=False)
        for l in layers:
            gt, pm = out.pooling_gt[l].float(), out.predict_mask[l].float()
            acc["loss"] += F.smooth_l1_loss(pm, gt).item()
            g = gt.sum(dim=-2).clamp(min=0)
            q = pm.sum(dim=-2)
            n_blocks = g.size(-1); total = g.sum().item() + 1e-12
            k = max(1, int(n_blocks * a.keep))
            top_g = torch.topk(g, k, dim=-1).indices[0]
            top_q = torch.topk(q, k, dim=-1).indices[0]
            acc["recall"] += len(set(top_g.tolist()) & set(top_q.tolist())) / k
            acc["oracle"] += g[0, top_g].sum().item() / total
            for m in modes:
                kk = choose_num_blocks(q, l, a.keep, mode=m)
                sel = torch.topk(q, kk, dim=-1).indices[0]
                acc_mode[m]["kept"] += kk / n_blocks
                acc_mode[m]["coverage"] += g[0, sel].sum().item() / total
                per_layer_kept[m][l] += kk / n_blocks
        del out
norm = len(starts) * len(layers)
res = {
    "name": a.name, "jenga_pred": pred_mode, "predictor_path": a.predictor_path,
    "seq_len": a.seq_len, "samples": len(starts),
    "recall_at_keep": acc["recall"] / norm, "smoothl1": acc["loss"] / norm,
    "oracle_coverage_at_keep": acc["oracle"] / norm, "n_params_predictor": n_params,
    "modes": {m: {"kept": v["kept"] / norm, "coverage": v["coverage"] / norm,
                  "kept_per_layer": [round(per_layer_kept[m][l] / len(starts), 3) for l in layers]}
              for m, v in acc_mode.items()},
    "seconds": round(time.time() - t0, 1),
}
print(json.dumps(res, indent=2))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "a") as f: f.write(json.dumps(res) + "\n")
