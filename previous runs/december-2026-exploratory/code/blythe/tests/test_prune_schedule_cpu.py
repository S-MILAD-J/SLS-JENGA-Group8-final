import contextlib
import io
import os
import re
import sys
import tempfile

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers import TrainingArguments

os.environ["JENGA_PRED"] = "base"
os.environ.pop("JENGA_PRUNE_INTERVAL", None)
from jenga.models.predictor import PrunableAttnPredictor  # noqa: E402
from jenga.trainer.predictor_trainer import DynamicPruningPredictorTrainer  # noqa: E402

DIM, HEADS, HIDDEN, L, N_LAYERS = 4, 2, 16, 128, 2
PRUNE_EVERY, STEPS = 10, 40


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = PrunableAttnPredictor(DIM, HIDDEN, n_head=HEADS)
        with torch.no_grad():
            for lin in (self.predictor.qlinear1, self.predictor.klinear1):
                lin.weight.abs_()
                lin.weight[: HIDDEN // 2] *= -1

    def forward(self, x):
        return x * 1.0, self.predictor(x)


class Toy(nn.Module):
    def __init__(self, grad_ckpt):
        super().__init__()
        self.layers = nn.ModuleList(Layer() for _ in range(N_LAYERS))
        self.grad_ckpt = grad_ckpt

    def forward(self, x, target):
        h = x.requires_grad_(True)
        pms, gts = [], []
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                h, pm = torch.utils.checkpoint.checkpoint(layer.__call__, h, use_reentrant=True)
            else:
                h, pm = layer(h)
            pms.append(pm)
            gts.append(target.to(pm.dtype))
        return {"loss": None, "predict_mask": pms, "pooling_gt": gts}


class Data(torch.utils.data.Dataset):
    def __init__(self, n=400):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, L, DIM * HEADS, generator=g)
        self.t = torch.rand(n, L // 64, L // 64, generator=g) * 3
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return {"x": self.x[i], "target": self.t[i]}


def run(grad_ckpt, ga=1):
    torch.manual_seed(0)
    model = Toy(grad_ckpt)
    buf = io.StringIO()
    with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(buf):
        args = TrainingArguments(output_dir=out, max_steps=STEPS, per_device_train_batch_size=1,
                                 gradient_accumulation_steps=ga, learning_rate=2e-5, warmup_steps=2,
                                 lr_scheduler_type="constant_with_warmup", weight_decay=0.0,
                                 use_cpu=True, logging_steps=1000, save_strategy="no", report_to="none",
                                 remove_unused_columns=False, disable_tqdm=True)
        DynamicPruningPredictorTrainer(prune_interval=PRUNE_EVERY, model=model, args=args,
                                       train_dataset=Data()).train()
    log = buf.getvalue()
    calls = [int(m) for m in re.findall(r"\[prune-schedule\] global_step=(\d+)", log)]
    pruned = [(int(a), int(b)) for a, b in
              re.findall(r"\[prune_neurons\] \S+ global_step=(\d+) forward_steps=(\d+) zero", log)]
    skipped = re.findall(r"\[prune_neurons\] \S+ SKIP global_step=(\d+)", log)
    return calls, pruned, skipped, model.layers[0].predictor.get_current_outdims()


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name, flush=True)

calls, pruned, skipped, dims = run(grad_ckpt=True)
print("gradient checkpointing, GA=1:")
print("  schedule calls at global_step:", calls)
print("  pruned (global_step, forward_steps), one per layer:", pruned)
print("  layer 0 sizes after training:", dims)
check("pruning at global_step 10, 20, 30 only, once each", calls == [10, 20, 30])
check("every layer pruned at each scheduled step", [s for s, _ in pruned] == [10] * N_LAYERS + [20] * N_LAYERS + [30] * N_LAYERS)
check("forward_steps logged = 21, 20, 20 (job 10: 201, 200, 200)",
      [f for _, f in pruned[::N_LAYERS]] == [2 * PRUNE_EVERY + 1, 2 * PRUNE_EVERY, 2 * PRUNE_EVERY])
check("pruning really changed the layer", dims["q1_outdim"] < HIDDEN)

calls, pruned, skipped, _ = run(grad_ckpt=False)
print("no gradient checkpointing, GA=1: pruned", pruned[::N_LAYERS])
check("without checkpointing forward_steps = 11, 10, 10",
      [f for _, f in pruned[::N_LAYERS]] == [PRUNE_EVERY + 1, PRUNE_EVERY, PRUNE_EVERY])

calls, pruned, skipped, _ = run(grad_ckpt=True, ga=4)
print("gradient checkpointing, GA=4: schedule calls", calls, "| pruned", pruned[::N_LAYERS],
      "| skipped", len(skipped))
check("GA=4: schedule reached 4 times per scheduled step", calls == [10] * 4 + [20] * 4 + [30] * 4)
check("GA=4: but each layer pruned only once per scheduled step (guard)",
      [s for s, _ in pruned] == [10] * N_LAYERS + [20] * N_LAYERS + [30] * N_LAYERS)
check("GA=4: the 3 extra calls per step are skipped by the forward_steps guard", len(skipped) == 3 * 3 * N_LAYERS)
sys.exit(0 if ok else 1)
