import importlib
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch

failures = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   ({detail})" if detail else ""))
    if not cond:
        failures.append(name)



import jenga.novelty as nv

s64 = torch.rand(1, 64)
check("fixed keeps int(64*0.4)=25", nv.choose_num_blocks(s64, 20, 0.4, mode="fixed") == 25)
grad = [nv.choose_num_blocks(s64, l, 0.4, mode="gradual") for l in range(15, 31)]
check("gradual: 44 -> 16, average ~0.396", grad[0] == 44 and grad[-1] == 16 and abs(sum(grad) / 16 / 64 - 0.396) < 0.002,
      str(grad))
lin = [nv.choose_num_blocks(s64, l, 0.4, mode="linear") for l in range(15, 31)]
check("linear: 38 -> 12, average ~0.392", lin[0] == 38 and lin[-1] == 12 and abs(sum(lin) / 16 / 64 - 0.392) < 0.002,
      str(lin))
A = torch.tensor([[50., 30, 10, 3, 2, 2, 1, 1, 1, 0]])
B = torch.tensor([[15., 14, 13, 12, 11, 10, 9, 8, 5, 3]])
check("adaptive, focused text (example A) keeps 3", nv.choose_num_blocks(A, 20, 0.4, mode="adaptive") == 3)
check("adaptive, spread text (example B) keeps 8", nv.choose_num_blocks(B, 20, 0.4, mode="adaptive") == 8)
check("adaptive, order of blocks does not matter",
      nv.choose_num_blocks(A[:, torch.randperm(10)], 20, 0.4, mode="adaptive") == 3)
neg = torch.tensor([[50., 30, 10, -100, -100, 2, 1, 1, 1, 0]])
check("adaptive ignores negative scores", nv.choose_num_blocks(neg, 20, 0.4, mode="adaptive") == 3)
check("adaptive, all scores negative -> lower bound (20%)",
      nv.choose_num_blocks(-torch.rand(1, 64), 20, 0.4, mode="adaptive") == int(64 * 0.2))
check("adaptive, flat scores -> upper bound (80%)",
      nv.choose_num_blocks(torch.ones(1, 64), 20, 0.4, mode="adaptive") == int(64 * 0.8))
try:
    os.environ["JENGA_MODE"] = "adaptiv"; nv.get_mode(); ok = False
except ValueError:
    ok = True
os.environ.pop("JENGA_MODE")
check("a typo in JENGA_MODE stops with an error", ok)
check("JENGA_MODE not set -> fixed (original Jenga)", nv.get_mode() == "fixed")


DIM, NH, T = 16, 4, 256
for mode in ["base", "pool", "headw"]:
    os.environ["JENGA_PRED"] = mode
    import jenga.models.predictor as P
    importlib.reload(P)
    torch.manual_seed(0)
    train = P.PrunableAttnPredictor(dim=DIM, hidden_dim=32, n_head=NH)
    x = torch.randn(1, T, NH * DIM)
    out = train(x)
    check(f"[{mode}] train predictor output shape [1, 4, 4]", tuple(out.shape) == (1, T // 64, T // 64), str(tuple(out.shape)))
    out.sum().backward()
    check(f"[{mode}] gradient reaches qlinear1", train.qlinear1.weight.grad is not None and train.qlinear1.weight.grad.abs().sum() > 0)
    if mode == "headw":
        check("[headw] gradient reaches head_w", train.head_w.grad is not None and train.head_w.grad.abs().sum() > 0)
        check("[headw] head_w starts at 1 (= original predictor)", torch.all(train.head_w == 1).item())
    in_expected = DIM if mode == "pool" else DIM * 64
    check(f"[{mode}] qlinear1 input size {in_expected}", train.qlinear1.in_features == in_expected)


    with torch.no_grad():
        train.total_count = 10; train.forward_steps = 100
        for b in ["dead_count_q1", "dead_count_q2", "dead_count_k1", "dead_count_k2"]:
            getattr(train, b).zero_()
        train.dead_count_q1[:8] = 10; train.dead_count_k1[:5] = 10
    train.prune_neurons(step_count_threshold=100, zero_ratio_threshold=0.8)
    dims = train.get_current_outdims()
    check(f"[{mode}] pruning shrinks q1 32->24 and k1 32->27", dims["q1_outdim"] == 24 and dims["k1_outdim"] == 27, str(dims))


    saved = {n: t.detach().clone() for n, t in train.named_parameters()}
    infer = P.PrunableAttnPredictorInfer(dim=DIM, hidden_dim=512, n_head=NH, **dims)
    own = infer.state_dict(); loaded = 0
    for k, v in saved.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v); loaded += 1
    with torch.no_grad():
        for n, t in infer.named_parameters():
            if n.endswith(".bias"): t.zero_()
    check(f"[{mode}] all {len(saved)} trained tensors load into the inference predictor", loaded == len(saved),
          f"{loaded}/{len(saved)}")
    with torch.no_grad():
        same = torch.allclose(train(x), infer(x), atol=1e-5)
    check(f"[{mode}] inference predictor gives the same scores as the trained one", same)

    swapped = P.make_infer_predictor(train, dims)
    ckpt = {n: t.detach().clone() for n, t in infer.named_parameters()}
    with torch.no_grad():
        for n, t in ckpt.items():
            if n.endswith(".bias"): t.normal_()
    own = swapped.state_dict(); n_ok = 0
    for k, v in ckpt.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v); n_ok += 1
    check(f"[{mode}] checkpoint WITH biases loads completely into the analysis predictor", n_ok == len(ckpt),
          f"{n_ok}/{len(ckpt)}")
    infer.load_state_dict(swapped.state_dict(), strict=False)
    with torch.no_grad():
        check(f"[{mode}] analysis predictor = inference predictor (biases used)", torch.allclose(swapped(x), infer(x), atol=1e-5))
os.environ.pop("JENGA_PRED")


for script in ["src/experiment/ablation/predictor/llama_rp.py", "src/experiment/ablation/predictor/opt_rp.py"]:
    text = open(os.path.join(ROOT, script)).read()
    check(f"{script} trains predictor.head_w", "'predictor.head_w' in n" in text)

print()
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All CPU checks passed.")
