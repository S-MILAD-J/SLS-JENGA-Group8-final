import os
import sys
import tempfile

import torch
import torch.nn as nn
from transformers import TrainingArguments, TrainerCallback

os.environ["JENGA_PRED"] = "headw"
from jenga.models.predictor import PrunableAttnPredictor  # noqa: E402
from jenga.trainer.predictor_trainer import DynamicPruningPredictorTrainer  # noqa: E402

DIM, HEADS, HIDDEN, L = 4, 2, 16, 128
PRUNE_EVERY, STEPS = 10, 40


class Toy(nn.Module):
    """Stands in for the Llama model: hidden states -> predictor -> (prediction, ground truth)."""
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.predictor = PrunableAttnPredictor(DIM, HIDDEN, n_head=HEADS)
        with torch.no_grad():
            for lin in (self.predictor.qlinear1, self.predictor.klinear1):
                lin.weight.abs_()
                lin.weight[: HIDDEN // 2] *= -1
        self.to(dtype)

    def forward(self, x, target):
        pm = self.predictor(x.to(self.dtype))
        return {"loss": None, "predict_mask": [pm], "pooling_gt": [target.to(pm.dtype)]}


class Data(torch.utils.data.Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(64, L, DIM * HEADS, generator=g)
        self.t = torch.rand(64, L // 64, L // 64, generator=g) * 3
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return {"x": self.x[i], "target": self.t[i]}


class Snap(TrainerCallback):
    def __init__(self, model): self.model, self.after_prune = model, None
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 3 * PRUNE_EVERY + 2:
            self.after_prune = self.model.predictor.qlinear1.weight.detach().float().clone()


def run(fix, bf16=True):
    os.environ["JENGA_PRED_FIX"] = "1" if fix else "0"
    torch.manual_seed(0)
    model = Toy(torch.bfloat16 if bf16 else torch.float32)
    snap = Snap(model)
    with tempfile.TemporaryDirectory() as out:
        args = TrainingArguments(output_dir=out, max_steps=STEPS, per_device_train_batch_size=1,
                                 learning_rate=2e-5, warmup_steps=2, lr_scheduler_type="constant_with_warmup",
                                 adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0, bf16=bf16, use_cpu=True,
                                 logging_steps=100, save_strategy="no", report_to="none",
                                 remove_unused_columns=False)
        tr = DynamicPruningPredictorTrainer(prune_interval=PRUNE_EVERY, model=model, args=args,
                                            train_dataset=Data(), callbacks=[snap])
        tr.train()
    p = model.predictor
    moved = (p.qlinear1.weight.detach().float() - snap.after_prune).abs().max().item()
    return {"pruned_to": p.qlinear1.out_features, "moved_after_prune": moved,
            "head_w_max_change": (p.head_w.detach().float() - 1).abs().max().item(),
            "weight_dtype": str(p.qlinear1.weight.dtype), "counter_dtype": str(p.dead_count_q1.dtype)}


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)

orig = run(fix=False)
print("original code:", orig)
orig32 = run(fix=False, bf16=False)
print("original code, float32:", orig32)
new = run(fix=True)
print("with fixes:   ", new)
check("pruning happened", orig["pruned_to"] < HIDDEN and new["pruned_to"] < HIDDEN)
check("original code: pruned layer NOT updated after pruning (the bug)", orig["moved_after_prune"] == 0)
check("original code in float32: pruned layer still NOT updated (stale optimizer, not only bf16)",
      orig32["moved_after_prune"] == 0)
check("original code: head_w stays exactly 1 (the bug)", orig["head_w_max_change"] == 0)
check("fix: pruned layer IS updated after pruning", new["moved_after_prune"] > 0)
check("fix: head_w moves away from 1", new["head_w_max_change"] > 1e-3)
check("fix: predictor weights float32", new["weight_dtype"] == "torch.float32")
check("fix: dead-neuron counters float32", new["counter_dtype"] == "torch.float32")
sys.exit(0 if ok else 1)
