import argparse
import math
import os

import torch

D = 128
LINS = ("qlinear1", "qlinear2", "qlinear3", "klinear1", "klinear2", "klinear3")




INIT_BOUND = {"1": 1 / math.sqrt(8192),
              "2": 1 / math.sqrt(128),
              "3": 1 / math.sqrt(4096)}


def bias_verdict(sd, lr, steps):
    travel = lr * steps
    biases = {n: torch.cat([v.float().flatten() for k, v in sd.items() if k.endswith(f"{n}.bias")])
              for n in LINS if any(k.endswith(f"{n}.bias") for k in sd)}
    if not biases:
        return "A", "no bias tensors saved -> trained with bias=False; the bias hypothesis is RULED OUT for this checkpoint"
    if all(bool((t == 0).all()) for t in biases.values()):
        return "A", "all biases are exactly 0 -> added afterwards, never trained; the bias hypothesis is RULED OUT"




    ratios = sorted(t.abs().mean().item() / (INIT_BOUND[n[-1]] / 2) for n, t in biases.items())
    zero_init = ratios[len(ratios) // 2] < 0.3
    if zero_init:
        mx = max(t.abs().max().item() for t in biases.values())
        neg1 = [100 * (biases[n] < 0).float().mean().item() for n in ("qlinear1", "klinear1") if n in biases]
        detail = "\n".join(f"      {n}: max|b| {t.abs().max():.4f}, mean|b| {t.abs().mean():.4f} "
                           f"(uniform init would give ~{INIT_BOUND[n[-1]]/2:.4f}), negative {100*(t < 0).float().mean():.0f}%"
                           for n, t in biases.items())
        if mx > travel * 1.10:
            return "C", (f"biases started at 0 (HF init) and were TRAINED, but max|b| {mx:.4f} > lr*steps {travel:.4f} -> "
                         "larger lr or more steps than these settings.\n" + detail)
        return "B", (f"biases started at 0 (HF init) and were TRAINED; max|b| {mx:.4f} <= lr*steps {travel:.4f}, so "
                     f"consistent with these settings; first-layer biases {', '.join(f'{x:.0f}%' for x in neg1)} negative. "
                     "Hypothesis SUPPORTED enough for the controlled bias=False vs bias=True run.\n" + detail)
    lines, beyond_reach, beyond_init = [], 0.0, 0.0
    for n, t in biases.items():
        init = INIT_BOUND[n[-1]]
        reach = init + travel
        f_init = (t.abs() > init * 1.02).float().mean().item()
        f_reach = (t.abs() > reach * 1.10).float().mean().item()
        beyond_init = max(beyond_init, f_init)
        beyond_reach = max(beyond_reach, f_reach)
        lines.append(f"      {n}: init bound {init:.4f}, reachable {reach:.4f}; beyond init {100*f_init:.1f}%, "
                     f"beyond reachable {100*f_reach:.1f}%, negative {100*(t < 0).float().mean():.0f}%")
    detail = "\n".join(lines)
    if beyond_reach > 0.05:
        return "C", ("biases are TRAINED, but more than lr*steps allows (> init bound + "
                     f"{travel:.4f}) -> the authors trained with biases AND a larger lr or more steps. A bias=True run with "
                     "our identical settings is unlikely to reproduce their pruning on its own.\n" + detail)
    if beyond_init > 0.01:
        return "B", ("biases are nonzero and have moved beyond their init range, within what lr*steps allows -> "
                     "consistent with bias=True under the released settings. Hypothesis SUPPORTED enough for the "
                     "controlled bias=False vs bias=True run.\n" + detail)
    return "B?", ("biases are nonzero but all inside the init range -> they barely trained; consistent with bias=True, "
                  "but weak support. The controlled run is still the only real test, expect a small effect.\n" + detail)


def main(folder, lr=2e-5, steps=400):
    sd = torch.load(os.path.join(folder, "predictor.pth"), map_location="cpu")
    cfg = torch.load(os.path.join(folder, "pruned_config.pth"), map_location="cpu")["layers"]
    w = sum(v.numel() for k, v in sd.items() if k.endswith(".weight"))
    b = sum(v.numel() for k, v in sd.items() if k.endswith(".bias"))
    other = {}
    for k, v in sd.items():
        if not k.endswith((".weight", ".bias")):
            other[k.split(".")[-1]] = other.get(k.split(".")[-1], 0) + v.numel()
    in_dim = next(v.shape[1] for k, v in sd.items() if k.endswith("qlinear1.weight"))
    dtypes = sorted({str(v.dtype).replace("torch.", "") for v in sd.values()})
    per = {n: 0 for n in LINS}
    for k, v in sd.items():
        for n in per:
            if f".{n}." in k:
                per[n] += v.numel()
    total = w + b + sum(other.values())
    print(f"== {folder}")
    print(f"   layers={len(cfg)}  input size={in_dim}  dtypes={dtypes}  tensors={len(sd)}")
    print(f"   weights={w/1e6:.2f}M  biases={b/1e6:.3f}M  other={other}  TOTAL={total/1e6:.1f}M")
    for n, c in per.items():
        print(f"   {n:9s} {c/1e6:7.2f}M  ({100*c/(w+b):4.1f}%)")
    print("   layer   q1    q2   k1    k2   params/layer (formula, weights only)")
    for i in sorted({0, 1, len(cfg) // 2 - 1, len(cfg) // 2, len(cfg) - 2, len(cfg) - 1}):
        c = cfg[i]
        if c is None:
            continue
        q1, q2, k1, k2 = c["q1_outdim"], c["q2_outdim"], c["k1_outdim"], c["k2_outdim"]
        f = in_dim * q1 + q1 * q2 + q2 * D + in_dim * k1 + k1 * k2 + k2 * D
        print(f"   {i:5d} {q1:4d} {q2:5d} {k1:4d} {k2:5d}   {f/1e6:.2f}M")
    q1s = [c["q1_outdim"] for c in cfg if c]
    k1s = [c["k1_outdim"] for c in cfg if c]
    q2s = [c["q2_outdim"] for c in cfg if c]
    k2s = [c["k2_outdim"] for c in cfg if c]
    unpruned = sum(1 for c in cfg if c and c["q1_outdim"] >= 128 and c["k1_outdim"] >= 128)
    print(f"   q1 min/mean/max = {min(q1s)}/{sum(q1s)/len(q1s):.1f}/{max(q1s)}   "
          f"k1 = {min(k1s)}/{sum(k1s)/len(k1s):.1f}/{max(k1s)}   "
          f"q2 mean = {sum(q2s)/len(q2s):.0f}   k2 mean = {sum(k2s)/len(k2s):.0f}")
    print(f"   layers whose first hidden layer is still >= 128 (never pruned below 128): {unpruned} of {len(cfg)}")
    if max(q1s + k1s) > 128:
        print(f"   NOTE: first layer wider than 128 in {sum(1 for c in cfg if c and max(c['q1_outdim'], c['k1_outdim']) > 128)}"
              f" layer(s) (max {max(q1s + k1s)}). Pruning only removes units, so this predictor STARTED with a first "
              f"layer of at least {max(q1s + k1s)} units (our training code uses hidden_dim=128).")

    if b == 0:
        print("   biases: NONE saved (= trained with bias=False, like the released training code)")
        note = "none"
    else:
        print("   biases:  name        max|b|    mean|b|   frac<0   default-init bound 1/sqrt(fan_in before pruning)")
        allzero = True
        for n in LINS:
            vals = [v.float().flatten() for k, v in sd.items() if k.endswith(f"{n}.bias")]
            if not vals:
                continue
            t = torch.cat(vals)
            allzero &= bool((t == 0).all())

            fan_in = {"1": in_dim, "2": 128, "3": D * 64}[n[-1]]
            bound = 1 / math.sqrt(fan_in)
            print(f"            {n:9s} {t.abs().max():9.4f} {t.abs().mean():9.4f} {(t < 0).float().mean():7.2f}   {bound:.4f}")
        mid = len(cfg) // 2 - 1
        for n in ("qlinear1", "klinear1"):
            key = next((k for k in sd if k.endswith(f"layers.{mid}.self_attn.predictor.{n}.bias")), None)
            if key is not None and sd[key].numel() <= 16:
                print(f"            layer {mid} {n}.bias = {[round(x, 4) for x in sd[key].float().tolist()]}")
        note = "all-zero" if allzero else "nonzero"
        print(f"   biases are {note}")
    v, why = bias_verdict(sd, lr, steps)
    print(f"   BIAS VERDICT {v}: {why}")
    note = f"{note}/{v}"
    print(f"CSV,{folder},{total/1e6:.1f},{w/1e6:.2f},{b/1e6:.3f},{sum(q1s)/len(q1s):.1f},{sum(k1s)/len(k1s):.1f},"
          f"{sum(q2s)/len(q2s):.0f},{sum(k2s)/len(k2s):.0f},{unpruned},{note}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="*", default=["checkpoints/predictor"])
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate of the training to compare with (job 10: 2e-5)")
    ap.add_argument("--steps", type=int, default=400, help="training steps (job 10: 400)")
    a = ap.parse_args()
    print("CSV,folder,total_M,weights_M,biases_M,q1_mean,k1_mean,q2_mean,k2_mean,layers_first_layer_unpruned,biases/verdict")
    for folder in a.folders:
        main(folder, a.lr, a.steps)
