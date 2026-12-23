import json
import os
import subprocess
import sys

from conftest import ROOT


def _run(root, stage, eid, status, config, metrics=None, extra=None):
    d = os.path.join(root, stage, eid)
    os.makedirs(d)
    man = {"experiment_id": eid, "stage": stage, "name": eid, "config": dict(config, stage=stage),
           "software": {"gpu_name": "NVIDIA L40", "torch": "2.1.2", "transformers": "4.45.2", "flash_attn": "2.6.3",
                        "peft": "0.13.2"},
           "upstream": {"jenga_src_sha256": "abc", "commit": "23764a6"}}
    man.update(extra or {})
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"))
    json.dump({"status": status}, open(os.path.join(d, "status.json"), "w"))
    if metrics is not None:
        json.dump(metrics, open(os.path.join(d, "metrics.json"), "w"))
    return d


def _bench_metrics(method, trial, mem, ms, L=4096):
    return {"trial": trial, "purpose": "memory", "model_tag": "llama2-7b", "method": method, "policy": "fixed",
            "sparse": 0.4, "seq_len": L, "grad_ckpt": False, "alloc_after_forward_GiB": mem,
            "peak_alloc_step_GiB": mem + 1, "peak_reserved_step_GiB": mem + 2, "reserved_after_step_GiB": mem + 2,
            "wall_ms": ms, "authors_total_ms": ms - 5, "event_total_ms": ms - 1, "forward_ms": ms / 3,
            "backward_ms": ms / 2, "optimizer_ms": 5, "throughput_tokens_per_s_wall": L / ms * 1000}


def _agg(tmp_path, kind, sel_lines, extra=()):
    sel = tmp_path / f"sel_{kind}.txt"
    sel.write_text("\n".join(sel_lines) + "\n# comment\n")
    out = tmp_path / f"out_{kind}"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "aggregate.py"), "--kind", kind, "--select",
                        str(sel), "--out", str(out), *extra], capture_output=True, text=True,
                       env=dict(os.environ, RUNS_ROOT=str(tmp_path / "runs")))
    return r, out


def test_bench_speedup_and_oom_rule(tmp_path):
    root = str(tmp_path / "runs")
    inputs = {"inputs": {"tokens_sha256": "in1"}}
    sel = []
    for t in range(3):
        for m, mem, ms in (("lora", 30 + t * 0.1, 1000), ("jenga", 20, 800)):
            cfg = {"purpose": "memory", "model_tag": "llama2-7b", "seq_len": 4096, "method": m, "trial": t}
            sel.append(_run(root, "s4", f"r{m}{t}", "completed", cfg, _bench_metrics(m, t, mem, ms), inputs))

    cfg8 = {"purpose": "memory", "model_tag": "llama2-7b", "seq_len": 8192, "method": "lora", "trial": 0}
    sel.append(_run(root, "s4", "oom8", "oom", cfg8, None, inputs))
    sel.append(_run(root, "s4", "j8", "completed", dict(cfg8, method="jenga"), _bench_metrics("jenga", 0, 40, 2000, 8192),
                    inputs))
    sel.append(_run(root, "s4", "unrelated_not_selected", "completed", dict(cfg8, method="jenga", trial=9),
                    _bench_metrics("jenga", 9, 1, 1, 8192), inputs))
    sel.pop()
    r, out = _agg(tmp_path, "bench", sel)
    assert r.returncode == 0, r.stderr
    s = json.load(open(out / "summary.json"))
    g4 = next(g for g in s["groups"] if g["seq_len"] == 4096)
    sp = g4["variants"]["jenga"]["speedup_vs_lora_wall"]
    assert sp["n"] == 3 and abs(sp["mean"] - 1.25) < 1e-9
    g8 = next(g for g in s["groups"] if g["seq_len"] == 8192)
    assert "speedup_vs_lora_wall" not in g8["variants"]["jenga"]
    assert s["n_included"] == 7 and len(s["excluded"]) == 1 and s["excluded"][0]["status"] == "oom"
    assert "unrelated_not_selected" not in json.dumps(s["included"])


def test_incompatible_runs_are_refused(tmp_path):
    root = str(tmp_path / "runs")
    cfg = {"purpose": "memory", "model_tag": "llama2-7b", "seq_len": 4096, "method": "lora", "trial": 0}
    a = _run(root, "s4", "a", "completed", cfg, _bench_metrics("lora", 0, 30, 1000))
    b = _run(root, "s4", "b", "completed", dict(cfg, method="jenga"), _bench_metrics("jenga", 0, 20, 900),
             {"software": {"gpu_name": "NVIDIA A100", "torch": "2.1.2", "transformers": "4.45.2",
                           "flash_attn": "2.6.3", "peft": "0.13.2"}})
    r, _ = _agg(tmp_path, "bench", [a, b])
    assert r.returncode != 0 and "gpu" in (r.stdout + r.stderr)


def _ft(root, label, seed, ppl, lora_init="L", order=None, mlp="memory-script"):
    cfg = {"label": label, "seed": seed, "jenga_mlp_mode": mlp}
    m = {"label": label, "seed": seed, "seq_len": 8192, "final_train_loss_mean": 2.0, "mean_loss_last_50": 1.9,
         "mean_step_time_s_excl_first5": 3.0, "finetune_peak_reserved_GiB_gradckpt": 17.0,
         "lora_init_sha256": f"{lora_init}{seed}", "sample_order_sha256": order or f"O{seed}",
         "predictor_sha256": None if label == "lora" else "P", "retention": {"mean_retention": 0.4}}
    d = _run(root, "s5_ft", f"ft_{label}_{seed}", "completed", cfg, m, {"inputs": {"tokens_sha256": "T"}})
    p = _run(root, "s5_ppl", f"ppl_{label}_{seed}", "completed", {"name": label},
             {"ppl_exp": ppl, "seq_len": 8192}, {"adapter_run": {"experiment_id": f"ft_{label}_{seed}"}})
    return d, p


def test_finetune_pairing(tmp_path):
    root = str(tmp_path / "runs")
    ft, pp = [], []
    for seed, base in ((42, 6.0), (1, 6.1), (123, 6.05)):
        for lab, off in (("lora", 0.0), ("jenga-fixed", 0.3), ("jenga-adaptive", 0.15), ("jenga-fixed-matched", 0.2)):
            d, p = _ft(root, lab, seed, base + off)
            ft.append(d)
            pp.append(p)
    psel = tmp_path / "ppl_sel.txt"
    psel.write_text("\n".join(pp))
    r, out = _agg(tmp_path, "finetune", ft, ["--ppl_select", str(psel)])
    assert r.returncode == 0, r.stderr
    s = json.load(open(out / "summary.json"))
    d = s["paired"]["jenga-adaptive - jenga-fixed-matched"]["ppl_s5_ppl_L8192"]
    assert d["n"] == 3 and abs(d["mean"] + 0.05) < 1e-9 and "ci95_low" in d
    assert not s["pairing_problems"]

    root2 = str(tmp_path / "runs2")
    a, _ = _ft(root2, "lora", 42, 6.0)
    b, _ = _ft(root2, "jenga-fixed", 42, 6.3, lora_init="X")
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "aggregate.py"), "--kind", "finetune",
                         "--select", str(_write(tmp_path / "s2.txt", [a, b])), "--out", str(tmp_path / "o2")],
                        capture_output=True, text=True)
    assert r2.returncode == 0
    assert any("lora_init" in p for p in json.load(open(tmp_path / "o2" / "summary.json"))["pairing_problems"])

    root3 = str(tmp_path / "runs3")
    a, _ = _ft(root3, "jenga-fixed", 42, 6.3)
    b, _ = _ft(root3, "jenga-adaptive", 42, 6.2, mlp="time-script")
    r3 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "aggregate.py"), "--kind", "finetune",
                         "--select", str(_write(tmp_path / "s3.txt", [a, b])), "--out", str(tmp_path / "o3")],
                        capture_output=True, text=True)
    assert r3.returncode == 0, r3.stderr
    assert any("MLP variants" in p for p in json.load(open(tmp_path / "o3" / "summary.json"))["pairing_problems"])


def _write(p, lines):
    p.write_text("\n".join(lines))
    return p
