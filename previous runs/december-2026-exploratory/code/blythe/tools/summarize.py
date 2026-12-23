import csv
import glob
import json
import os
import re
import statistics
import sys

TAG = os.environ.get("GPU_TAG", "l40")
METHODS = [("LoRA", "-baseline"), ("LongLoRA", "-llora"), ("Jenga", "")]
os.makedirs("blythe/results", exist_ok=True)


def table(headers, rows, csv_name):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths))
    print(line(headers)); print(line(["-" * w for w in widths]))
    for r in rows: print(line(r))
    with open(os.path.join("blythe/results", csv_name), "w", newline="") as f:
        csv.writer(f).writerows([headers] + rows)
    print(f"(saved blythe/results/{csv_name})\n")


def status(log, err):
    """'ok', 'OOM', 'FAILED' or 'not run'."""
    if not os.path.exists(log): return "not run"
    if os.path.exists(err):
        text = open(err, errors="ignore").read().lower()
        if "out of memory" in text or "cublas_status_alloc_failed" in text: return "OOM"
    return "ok"



def mem_from_log(path):
    """Last 'reserve' value (what the authors plot) and the highest 'peak memory', in GiB."""
    if not os.path.exists(path): return None, None
    lines = [l for l in open(path, errors="ignore") if "reserve:" in l]
    if len(lines) < 10: return None, None
    reserve = float(re.search(r"reserve:\s*([\d.]+)", lines[-1]).group(1))
    peak = max(float(re.search(r"peak memory:\s*([\d.]+)", l).group(1)) for l in lines)
    return reserve / 1024, peak / 1024


def memory():
    print(f"=== (a) GPU memory, 4 training steps. GiB. Ours = {TAG}, paper repo logs = A800 80GB ===")
    print("'reserved' = memory PyTorch held from the GPU (what the paper plots); "
          "'peak alloc' = largest amount actually used by tensors.\n")
    rows = []
    for model in ["opt-1.3b", "llama2"]:
        for L in [4096, 8192]:
            base = {}
            for name, suf in METHODS:
                ours = f"logs/end2end/memory/{model}-{L}-{TAG}{suf}.log"
                st = status(ours, ours[:-4] + ".err")
                r, pk = mem_from_log(ours)
                pr, _ = mem_from_log(f"logs/end2end/memory/{model}-{L}-a800{suf}.log")
                base[name] = (r, pr)
                rows.append([model, f"{L // 1024}K", name,
                             f"{r:.1f}" if r else st if st != "ok" else "FAILED",
                             f"{pk:.1f}" if pk else "-",
                             f"{pr:.1f}" if pr else "-"])

            (jr, jp), (lr, lp) = base["Jenga"], base["LoRA"]
            rows.append([model, f"{L // 1024}K", "LoRA/Jenga ratio",
                         f"{lr / jr:.2f}x" if (jr and lr) else "-", "",
                         f"{lp / jp:.2f}x" if (jp and lp) else "-"])
    table(["model", "seq", "method", f"reserved {TAG}", f"peak alloc {TAG}", "reserved A800 (paper)"],
          rows, "memory.csv")



def times_from_log(path):
    if not os.path.exists(path): return []
    return [float(m.group(1)) for l in open(path, errors="ignore")
            if (m := re.search(r"total time:\s*([\d.]+)", l))]


def step_time():
    print(f"=== (b) Time per fine-tuning step at 4K, milliseconds. Ours = {TAG} (mean of repeats), "
          "paper repo logs = A40 48GB ===\n")
    rows = []
    for model in ["opt-1.3b", "llama2"]:
        res = {}
        for name, suf in METHODS:
            samples = []
            for path in sorted(glob.glob(f"logs/end2end/time/{model}-4096-{TAG}r*{suf}.log")):
                if suf == "" and ("-baseline" in path or "-llora" in path): continue
                t = times_from_log(path)
                samples += t[1:] if len(t) > 1 else t
            ours = statistics.mean(samples) if samples else None
            sd = statistics.stdev(samples) if len(samples) > 1 else 0.0
            paper = times_from_log(f"logs/end2end/time/{model}-4096-a40{suf}.log")
            paper = paper[-1] if paper else None
            res[name] = (ours, paper)
            rows.append([model, name, f"{ours:.0f} ± {sd:.0f}" if ours else "-", len(samples),
                         f"{paper:.0f}" if paper else "-"])
        (jo, jp), (lo, lp) = res["Jenga"], res["LoRA"]
        rows.append([model, "speedup LoRA/Jenga", f"{lo / jo:.2f}x" if (jo and lo) else "-", "",
                     f"{lp / jp:.2f}x" if (jp and lp) else "-"])
    table(["model", "method", f"ms/step {TAG}", "n steps", "ms/step A40 (paper)"], rows, "step_time.csv")



def finetune():
    print("=== (c) Short OPT-1.3B fine-tune at 4K + perplexity on PG19 subset ===\n")
    rows = []
    for m in ["lora", "jenga", "jenga-trainedpred"]:
        p = f"blythe/runs/opt-1.3b-4096-{m}/train_summary.json"
        if os.path.exists(p):
            s = json.load(open(p))
            rows.append([m, s["steps"], f"{s['last_logged_loss']:.3f}" if s["last_logged_loss"] else "-",
                         f"{s['mean_step_time_s'] * 1000:.0f}", f"{s['peak_reserved_GiB']:.1f}"])
        else:
            rows.append([m, "not run", "-", "-", "-"])
    table(["train method", "steps", "last train loss", "ms/step", "peak reserved GiB"], rows, "finetune_train.csv")

    rows = []
    if os.path.exists("blythe/results/ppl_opt.jsonl"):
        latest = {}
        for line in open("blythe/results/ppl_opt.jsonl"):
            r = json.loads(line); latest[r["name"]] = r
        for r in latest.values():
            rows.append([r["name"], f"{r['ppl']:.2f}", f"{r['ppl_pos_lt_2048']:.2f}",
                         f"{r['ppl_pos_ge_2048']:.2f}", r["tokens"]])
    table(["model", "PPL (all)", "PPL pos<2048", "PPL pos>=2048", "eval tokens"], rows, "finetune_ppl.csv")



def ppl_llama():
    print("=== Llama-2-7B authors' adapters, PG19. Ours = 2M-token subset, "
          "paper = full test set (Table 7: LoRA 6.95, Jenga 7.11 at 8K) ===\n")
    def grab(path):
        if not os.path.exists(path): return None
        hits = re.findall(r"'val_perplexity':\s*([\d.]+)", open(path, errors="ignore").read())
        return float(hits[0]) if hits else None
    rows = []
    for m in ["lora", "jenga"]:
        ours = grab(f"logs/end2end/accuracy/ppl-{m}-pg-8k-{TAG}-subset.log")
        paper = grab(f"logs/end2end/accuracy/ppl-{m}-pg.log")
        rows.append([m, f"{ours:.3f}" if ours else "-", f"{paper:.3f}" if paper else "-"])
    table(["adapter", f"PPL {TAG} (subset)", "PPL paper log (full)"], rows, "ppl_llama2.csv")


    rows = []
    for L in [8, 10, 12, 14, 16]:
        res = {}
        for m in ["lora", "jenga"]:
            path = (f"logs/end2end/accuracy/ppl-{m}-pg-8k-{TAG}-subset.log" if L == 8
                    else f"logs/end2end/accuracy/ppl-{m}-pg-{L}k-{TAG}-subset.log")
            if os.path.exists(path):
                txt = open(path, errors="ignore").read()
                hit = re.findall(r"'val_perplexity':\s*([\d.]+)", txt)
                ad = re.findall(r"adapter_used=(\S+)", txt)
                res[m] = (float(hit[0]) if hit else None, ad[-1] if ad else "rp/8k")
        if not res:
            continue
        lo, je = res.get("lora", (None, ""))[0], res.get("jenga", (None, ""))[0]
        rows.append([f"{L}K", f"{lo:.3f}" if lo else ("FAILED" if "lora" in res else "-"),
                     f"{je:.3f}" if je else ("FAILED" if "jenga" in res else "-"),
                     f"{(je / lo - 1) * 100:+.1f}%" if (lo and je) else "-",
                     res.get("jenga", res.get("lora"))[1].replace("checkpoints/peft_model/", "")])
    if rows:
        print()
        table(["context", "PPL LoRA", "PPL Jenga", "Jenga vs LoRA", "adapter used"], rows, "ppl_llama2_lengths.csv")



NOVELTY_MODES = ["fixed", "gradual", "linear", "adaptive"]


def kept_from_log(path):
    """Average share of blocks kept in layers 15-30, from the JENGA_LOG lines."""
    if not os.path.exists(path): return None
    vals = [int(m.group(1)) / int(m.group(2)) for l in open(path, errors="ignore")
            if (m := re.search(r"JENGA_LOG .* kept=(\d+) of=(\d+)", l))]
    return sum(vals) / len(vals) if vals else None


def novelty_memory():
    print(f"=== Novelty (job 08): Jenga GPU memory on Llama-2-7B per block-selection rule, {TAG}. GiB ===")
    print("'fixed' = original Jenga. 'kept' = average share of blocks kept in layers 15-30.\n")
    rows = []
    for L in [4096, 8192]:
        ref = None
        for mode in NOVELTY_MODES:
            log = f"logs/end2end/memory/llama2-{L}-{TAG}-{mode}.log"
            st = status(log, log[:-4] + ".err")
            r, pk = mem_from_log(log)
            if mode == "fixed": ref = r
            kept = kept_from_log(log)
            rows.append([f"{L // 1024}K", mode, f"{r:.1f}" if r else (st if st != "ok" else "FAILED"),
                         f"{pk:.1f}" if pk else "-", f"{kept:.3f}" if kept else "-",
                         f"{r - ref:+.1f}" if (r and ref and mode != "fixed") else "-"])
    table(["seq", "rule", "reserved GiB", "peak alloc GiB", "kept", "vs fixed"], rows, "novelty_memory.csv")


def novelty_coverage():
    print("=== Novelty (jobs 09/10): predictor quality and block-selection rules, Llama-2-7B ===")
    print("recall@0.4: share of the truly most important 40% blocks that the predictor also picks.")
    print("kept: share of blocks kept (cost). coverage: share of the REAL attention inside the kept blocks (quality).\n")
    path = "blythe/results/novelty_eval.jsonl"
    if not os.path.exists(path):
        print("(no results yet)\n"); return
    latest = {}
    for line in open(path):
        r = json.loads(line); latest[r["name"]] = r
    rows = [[r["name"], r["jenga_pred"], f"{r['recall_at_keep']:.3f}", f"{r['smoothl1']:.4f}",
             f"{r['n_params_predictor'] / 1e6:.1f}", f"{r['oracle_coverage_at_keep']:.3f}"] for r in latest.values()]
    table(["predictor", "JENGA_PRED", "recall@0.4", "SmoothL1", "params (M)", "best possible coverage @0.4"],
          rows, "novelty_predictor.csv")
    rows = []
    for r in latest.values():
        for mode, v in r["modes"].items():
            rows.append([r["name"], mode, f"{v['kept']:.3f}", f"{v['coverage']:.3f}",
                         f"{v['coverage'] / v['kept']:.2f}" if v["kept"] else "-"])
    table(["predictor", "rule", "kept", "coverage", "coverage per kept"], rows, "novelty_coverage.csv")


def novelty_ppl():
    print(f"=== Novelty (job 11): Llama-2-7B fine-tuned at 8K with each rule, PG19 2M-token subset, {TAG} ===")
    print("run names: <rule>[-s<JENGA_SPARSE>][-seed<SEED>]; no suffix = default share 0.4 and seed 42\n")
    rows = []
    logs = sorted(glob.glob(f"logs/end2end/accuracy/ppl-novelty-*-8k-{TAG}.log"))
    order = {m: i for i, m in enumerate(NOVELTY_MODES)}
    def key(path):
        run = path.split("ppl-novelty-")[1][: -len(f"-8k-{TAG}.log")]
        return (order.get(run.split("-")[0], 99), run)
    for log in sorted(logs, key=key):
        run = log.split("ppl-novelty-")[1][: -len(f"-8k-{TAG}.log")]
        hits = re.findall(r"'val_perplexity':\s*([\d.]+)", open(log, errors="ignore").read())
        sp = f"blythe/runs/llama2-8192-ft-{run}/train_summary.json"
        s = json.load(open(sp)) if os.path.exists(sp) else {}
        if s.get("train_runtime_s"):
            tmin = f"{s['train_runtime_s'] / 60:.1f}"
        elif s.get("steps") and s.get("mean_step_time_s"):
            tmin = f"~{s['steps'] * s['mean_step_time_s'] / 60:.1f}"
        else:
            tmin = "-"
        pred = (os.path.basename(s["predictor_path"]) if s.get("predictor_path") else "authors (checkpoints/predictor)"
                if "-llama2-4096-predictor-" not in run else run.split("-llama2-4096-")[1])
        if s.get("predictor_params_in_model_M"):
            pred += f" ({s['predictor_params_in_model_M']:.1f}M)"
        rows.append([run, hits[0] if hits else "FAILED",
                     f"{s['last_logged_loss']:.3f}" if s.get("last_logged_loss") else "-",
                     f"{s['mean_step_time_s'] * 1000:.0f}" if s else "-",
                     tmin,
                     f"{s['peak_reserved_GiB']:.1f}" if s else "-", pred])
    table(["run", "PPL", "last train loss", "ms/step", "train time min",
           "peak reserved GiB (with grad. checkpointing)", "predictor"],
          rows, "novelty_ppl.csv")


what = sys.argv[1] if len(sys.argv) > 1 else "all"
jobs = {"memory": [memory], "time": [step_time], "finetune": [finetune], "ppl-llama": [ppl_llama],
        "novelty-memory": [novelty_memory], "novelty-coverage": [novelty_coverage], "novelty-ppl": [novelty_ppl],
        "novelty": [novelty_memory, novelty_coverage, novelty_ppl],
        "all": [memory, step_time, finetune, ppl_llama, novelty_memory, novelty_coverage, novelty_ppl]}
for f in jobs[what]:
    f()
