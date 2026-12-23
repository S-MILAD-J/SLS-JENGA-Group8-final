import argparse
import json
import os
import sys
import tempfile

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback, TrainingArguments

from jenga.models.predictor import PrunableAttnPredictor, PrunableAttnPredictorInfer
from jenga.trainer.predictor_trainer import DynamicPruningPredictorTrainer

DIM, HEADS, HIDDEN = 4, 2, 16
SEQ = 256
PRUNE_EVERY, STEPS = 10, 35

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


class Toy(nn.Module):
    """Hidden states -> authors' predictor -> (prediction, target), like modeling_llama_train_predictor."""

    def __init__(self, dtype, grad_ckpt=False):
        super().__init__()
        self.grad_ckpt = grad_ckpt
        self.predictor = PrunableAttnPredictor(DIM, HIDDEN, n_head=HEADS)
        with torch.no_grad():
            for lin in (self.predictor.qlinear1, self.predictor.klinear1):
                lin.weight.abs_()
                lin.weight[: HIDDEN // 2] *= -1
        self.to(dtype)
        self.dtype_ = dtype

    def forward(self, x, target):
        x = x.to(self.dtype_)
        if self.grad_ckpt and self.training:
            x.requires_grad_(True)
            pm = checkpoint(self.predictor, x, use_reentrant=True)
        else:
            pm = self.predictor(x)
        return {"loss": None, "predict_mask": [pm], "pooling_gt": [target.to(pm.dtype)]}


class Data(torch.utils.data.Dataset):
    def __init__(self, n=64):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, SEQ, DIM * HEADS, generator=g)
        self.t = torch.rand(n, SEQ // 64, SEQ // 64, generator=g) * 3

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i], "target": self.t[i]}


def make_args(out, bf16, steps=STEPS):
    return TrainingArguments(output_dir=out, max_steps=steps, per_device_train_batch_size=1,
                             gradient_accumulation_steps=1, learning_rate=2e-5, warmup_steps=2,
                             lr_scheduler_type="constant_with_warmup", adam_beta1=0.9, adam_beta2=0.95,
                             weight_decay=0.0, bf16=bf16, use_cpu=True, logging_steps=1000,
                             save_strategy="no", report_to="none", remove_unused_columns=False, seed=42)


class Snapshots(TrainerCallback):
    def __init__(self, model, trainer_ref):
        self.model, self.trainer_ref, self.snaps, self.prune_events = model, trainer_ref, {}, []

    def on_step_end(self, args, state, control, **kw):
        p = self.model.predictor
        self.snaps[state.global_step] = {
            "q2_obj": id(p.qlinear2.weight),
            "q2": p.qlinear2.weight.detach().float().clone(),
            "q2_in_opt": self._in_opt(p.qlinear2.weight),
        }

    def _in_opt(self, param):
        opt = self.trainer_ref[0].optimizer
        inner = getattr(opt, "optimizer", opt)
        return any(param is q for g in inner.param_groups for q in g["params"])


def run_trainer(bf16, grad_ckpt=False, steps=STEPS):
    torch.manual_seed(0)
    model = Toy(torch.bfloat16 if bf16 else torch.float32, grad_ckpt=grad_ckpt)
    ref = [None]
    snaps = Snapshots(model, ref)
    events = []
    orig = PrunableAttnPredictor.prune_neurons

    def spy(self, step_count_threshold=100, zero_ratio_threshold=0.8, **kw):
        events.append({"global_step": ref[0].state.global_step, "forward_steps": self.forward_steps,
                       "thresh": round(zero_ratio_threshold, 4)})
        return orig(self, step_count_threshold=step_count_threshold, zero_ratio_threshold=zero_ratio_threshold, **kw)

    PrunableAttnPredictor.prune_neurons = spy
    try:
        with tempfile.TemporaryDirectory() as out:
            tr = DynamicPruningPredictorTrainer(prune_interval=PRUNE_EVERY, model=model,
                                                args=make_args(out, bf16, steps),
                                                train_dataset=Data(), callbacks=[snaps])
            ref[0] = tr
            tr.train()
    finally:
        PrunableAttnPredictor.prune_neurons = orig
    return model, snaps, events, tr



def finding1_stale_optimizer(expect):
    """After pruning, are the NEW Linear parameters in the optimizer, and do they change?"""
    model, snaps, events, _ = run_trainer(bf16=False)
    s = snaps.snaps
    replaced = s[PRUNE_EVERY + 1]["q2_obj"] != s[PRUNE_EVERY - 1]["q2_obj"]
    check("F1 setup: pruning replaced qlinear2 with a new nn.Linear", replaced)
    in_opt = s[PRUNE_EVERY + 5]["q2_in_opt"]
    a, b = s[PRUNE_EVERY + 2]["q2"], s[2 * PRUNE_EVERY - 1]["q2"]
    moved = (a - b).abs().max().item() if a.shape == b.shape else float("nan")
    if expect == "original":
        check("F1 original: new qlinear2 weight is NOT in the optimizer after pruning", not in_opt)
        check("F1 original: new qlinear2 weight does not change between pruning rounds", moved == 0.0,
              f"max|dW|={moved:.3e}")
    else:
        check("F1 corrected: new qlinear2 weight IS in the optimizer after pruning", in_opt)
        check("F1 corrected: new qlinear2 weight is updated between pruning rounds", moved > 0.0,
              f"max|dW|={moved:.3e}")


def finding2_bf16(expect):
    """bf16 storage of predictor weights and dead-neuron counters."""

    for value in (1.0, 0.011, 0.002):
        p = nn.Parameter(torch.full((1000,), value, dtype=torch.bfloat16))
        opt = torch.optim.AdamW([p], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0)
        for _ in range(100):
            p.grad = torch.randn_like(p)
            opt.step()
        changed = (p.detach().float() != torch.tensor(value, dtype=torch.bfloat16).float()).float().mean().item()
        check(f"F2a fact: bf16 value {value} after 100 AdamW steps at lr 2e-5 - share of elements changed",
              True, f"{changed:.3f}")

    exact, bf = 0, torch.zeros(1, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    for _ in range(200):
        inc = int(torch.randint(1500, 2600, (1,), generator=g))
        exact += inc
        bf += inc
    rel = abs(bf.item() - exact) / exact
    check("F2b fact: dead-neuron counter accumulated in bf16 - relative error", True,
          f"exact={exact} bf16={bf.item():.0f} rel_err={rel:.3%}")

    model, snaps, events, tr = run_trainer(bf16=True)
    p = model.predictor
    wdt, cdt = p.qlinear2.weight.dtype, p.dead_count_q2.dtype
    if expect == "original":
        check("F2 original: predictor weights are bf16 during training", wdt == torch.bfloat16, str(wdt))
        check("F2 original: dead-neuron counters are bf16 during training", cdt == torch.bfloat16, str(cdt))
    else:
        check("F2 corrected: predictor weights are fp32 during training", wdt == torch.float32, str(wdt))
        check("F2 corrected: dead-neuron counters are fp32 during training", cdt == torch.float32, str(cdt))

    w0 = snaps.snaps[3]["q2"]
    w1 = snaps.snaps[PRUNE_EVERY - 1]["q2"]
    frac = (w0 != w1).float().mean().item()
    check(f"F2 ({expect}): share of qlinear2 elements that changed during 6 steps before the 1st pruning", True,
          f"{frac:.3f} (bf16 storage drops most updates; fp32 master weights keep them)")
    if expect == "original":
        check("F2 original: almost all bf16 updates are lost (share changed < 0.05)", frac < 0.05, f"{frac:.3f}")
    else:

        check("F2 corrected: updates are kept (share changed > 0.10, vs < 0.05 in bf16)", frac > 0.10, f"{frac:.3f}")


def finding3_bias_loading():
    """Released checkpoint has biases; the TRAINING class has none; the INFERENCE class has them."""
    train_cls = PrunableAttnPredictor(128, 128, n_head=32)
    infer_cls = PrunableAttnPredictorInfer(dim=128, hidden_dim=512, q1_outdim=20, q2_outdim=2500,
                                           k1_outdim=16, k2_outdim=2500)
    tk = set(train_cls.state_dict().keys())
    ik = set(n for n, _ in infer_cls.named_parameters())
    bias_t = [k for k in tk if k.endswith("bias")]
    bias_i = [k for k in ik if k.endswith("bias")]
    check("F3: training class PrunableAttnPredictor has no bias parameters", len(bias_t) == 0, f"{len(bias_t)}")
    check("F3: inference class PrunableAttnPredictorInfer (used by modeling_llama.py) has 6 biases",
          len(bias_i) == 6, f"{len(bias_i)}")

    ckpt = {k: v.clone() for k, v in infer_cls.state_dict().items()}
    fresh = PrunableAttnPredictor(128, 128, q1_outdim=20, q2_outdim=2500, k1_outdim=16, k2_outdim=2500, n_head=32)
    res = fresh.load_state_dict(ckpt, strict=False)
    check("F3: loading the released-style checkpoint into the training class silently drops the biases",
          len(res.unexpected_keys) == 6 and len(res.missing_keys) == 4,
          f"unexpected={len(res.unexpected_keys)} (biases), missing={len(res.missing_keys)} (dead_count buffers)")

    res2 = PrunableAttnPredictorInfer(dim=128, hidden_dim=512, q1_outdim=20, q2_outdim=2500,
                                      k1_outdim=16, k2_outdim=2500).load_state_dict(ckpt, strict=True)
    check("F3: the inference class used by Jenga fine-tuning/memory/time loads all 12 tensors strictly",
          not res2.missing_keys and not res2.unexpected_keys)


def finding4_schedule():
    """Pruning happens at optimizer (global) steps k*interval; forward_steps is a different counter."""
    for grad_ckpt in (False, True):
        _, _, events, tr = run_trainer(bf16=False, grad_ckpt=grad_ckpt)
        steps = [e["global_step"] for e in events]
        fwd = [e["forward_steps"] for e in events]
        exp_steps = [PRUNE_EVERY, 2 * PRUNE_EVERY, 3 * PRUNE_EVERY]
        check(f"F4 (grad_ckpt={grad_ckpt}): prune_neurons called exactly at global steps {exp_steps}",
              steps == exp_steps, f"got {steps}")
        thr = [e["thresh"] for e in events]
        check(f"F4 (grad_ckpt={grad_ckpt}): thresholds 0.8/0.75/0.7", thr == [0.8, 0.75, 0.7], f"got {thr}")
        check(f"F4 (grad_ckpt={grad_ckpt}): forward_steps at pruning (counter of predictor calls, not steps)",
              all(f >= PRUNE_EVERY for f in fwd), f"got {fwd}")
        check(f"F4 (grad_ckpt={grad_ckpt}): optimizer steps completed", tr.state.global_step == STEPS,
              f"{tr.state.global_step}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", choices=["original", "corrected"], required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    for k in ("JENGA_PRED_FIX", "JENGA_PRED_FIX_OPTIM", "JENGA_PRED_FIX_FP32"):
        os.environ.pop(k, None)
    if a.expect == "corrected":
        os.environ["JENGA_PRED_FIX"] = "1"
    finding1_stale_optimizer(a.expect)
    finding2_bf16(a.expect)
    finding3_bias_loading()
    finding4_schedule()
    n_fail = sum(not r["ok"] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed (expect={a.expect})")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"expect": a.expect, "results": RESULTS, "torch": torch.__version__}, f, indent=2)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
