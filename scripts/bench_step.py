import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="e.g. s2_bench_redpajama / s4_bench_pubmed")
    ap.add_argument("--purpose", choices=["memory", "time"], required=True)
    ap.add_argument("--model_family", choices=["llama", "opt"], required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--model_tag", required=True, help="llama2-7b / opt-1.3b")
    ap.add_argument("--method", choices=["lora", "longlora", "jenga"], required=True)
    ap.add_argument("--seq_len", type=int, required=True)
    ap.add_argument("--inputs", required=True, help="artefact .json with chunk_len == seq_len")
    ap.add_argument("--trial", type=int, required=True, help="0-based; selects the input chunks")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--measure", type=int, default=3)
    ap.add_argument("--predictor_dir", default=None)
    ap.add_argument("--policy", default="fixed", choices=["fixed", "gradual", "linear", "adaptive"])
    ap.add_argument("--sparse", type=float, default=0.4, help="config.sparse (authors' --thresh 0.4)")
    ap.add_argument("--jenga_mlp_mode", default=None, choices=[None, "memory-script", "time-script"],
                    help="default: memory-script for --purpose memory, time-script for --purpose time (as the authors)")
    ap.add_argument("--allow_random_opt_predictor", action="store_true",
                    help="OPT Jenga: reproduce the authors' randomly initialised predictor (labelled in the manifest)")
    ap.add_argument("--grad_ckpt", action="store_true", help="supplementary only; the paper excludes recomputation")
    ap.add_argument("--record_retention", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name_suffix", default="")
    a = ap.parse_args()

    from jrepro.upstream import ensure_importable, verify_upstream
    ensure_importable()
    from jrepro.runlog import Run

    mlp_mode = a.jenga_mlp_mode or ("memory-script" if a.purpose == "memory" else "time-script")
    cfg = vars(a).copy()
    cfg["jenga_mlp_mode"] = mlp_mode if (a.method == "jenga" and a.model_family == "llama") else None
    cfg["optimizer"] = {"name": "torch.optim.AdamW", "lr": 2e-5, "betas": [0.9, 0.95], "eps": 1e-8,
                        "weight_decay": 0.0, "scheduler": "constant_with_warmup", "warmup_steps": 20,
                        "max_grad_norm": 1.0}
    cfg["batch_size"], cfg["grad_accum"], cfg["precision"] = 1, 1, "bf16 weights + bf16 autocast (HF Trainer --bf16)"
    name = f"{a.purpose}-{a.model_tag}-{a.seq_len}-{a.method}"
    if a.method == "jenga" and a.policy != "fixed":
        name += f"-{a.policy}"
    if a.method == "jenga" and abs(a.sparse - 0.4) > 1e-9:
        name += f"-s{a.sparse:.4f}"
    if a.grad_ckpt:
        name += "-gc"
    name += f"-t{a.trial:02d}{a.name_suffix}"

    with Run(stage=a.stage, name=name, config=cfg) as run:
        import torch
        from jrepro.data import TokenArtifact
        from jrepro.models import build
        from jrepro.retention import RetentionRecorder
        from jrepro.selection import install, make_policy, uninstall

        run.update_manifest(upstream=verify_upstream())
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        art = TokenArtifact(a.inputs)
        if art.meta["chunk_len"] != a.seq_len:
            raise ValueError(f"inputs chunk_len {art.meta['chunk_len']} != seq_len {a.seq_len}")
        n_steps = a.warmup + a.measure
        first = a.trial * n_steps
        if first + n_steps > art.n_chunks():
            raise ValueError(f"trial {a.trial} needs chunks {first}..{first + n_steps - 1}, inputs have {art.n_chunks()}")
        chunk_ids = list(range(first, first + n_steps))
        run.update_manifest(inputs=art.identity(), chunk_ids=chunk_ids)

        policy = make_policy(a.policy) if a.method == "jenga" else None
        recorder = RetentionRecorder(policy) if (a.record_retention and a.method == "jenga") else None
        if a.method == "jenga" and a.model_family == "llama":
            install(policy, recorder)
        elif a.policy != "fixed":
            raise ValueError("selection policies are only implemented for Llama Jenga")
        model, tok, info = build(a.model_family, a.method, a.model_path, a.seq_len, predictor_dir=a.predictor_dir,
                                 jenga_mlp_mode=mlp_mode, sparse=a.sparse, seed=a.seed,
                                 allow_random_opt_predictor=a.allow_random_opt_predictor)
        run.update_manifest(model=info, policy=(policy.describe() if policy else {"policy": "fixed (authors)",
                                                                                  "sparse": a.sparse}))
        model.cuda()
        if a.grad_ckpt:
            model.config.use_cache = False
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        from transformers import get_constant_schedule_with_warmup
        sched = get_constant_schedule_with_warmup(opt, num_warmup_steps=20)
        G = 2 ** 30
        rows = []
        for step, cid in enumerate(chunk_ids):
            x = torch.from_numpy(art.chunk(cid)).view(1, -1).cuda()
            torch.cuda.synchronize()
            if recorder is not None:
                recorder.begin_step(step)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ev[0].record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=x)
            ev[1].record()
            alloc_after_fwd = torch.cuda.memory_allocated()
            reserved_after_fwd = torch.cuda.memory_reserved()
            peak_fwd = torch.cuda.max_memory_allocated()
            loss = out.loss
            del out
            torch.cuda.reset_peak_memory_stats()
            loss.backward()
            ev[2].record()
            peak_bwd = torch.cuda.max_memory_allocated()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            ev[3].record()
            torch.cuda.reset_peak_memory_stats()
            opt.step()
            ev[4].record()
            peak_opt = torch.cuda.max_memory_allocated()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1000
            fwd, bwd, clip, ostep = (ev[i].elapsed_time(ev[i + 1]) for i in range(4))
            r = {"step": step, "chunk_id": cid, "measured": step >= a.warmup, "loss": float(loss.item()),
                 "forward_ms": fwd, "backward_ms": bwd, "clip_ms": clip, "optimizer_ms": ostep,
                 "authors_total_ms": fwd + bwd + ostep, "event_total_ms": fwd + bwd + clip + ostep, "wall_ms": wall,
                 "alloc_after_forward_GiB": alloc_after_fwd / G, "reserved_after_forward_GiB": reserved_after_fwd / G,
                 "peak_alloc_forward_GiB": peak_fwd / G, "peak_alloc_backward_GiB": peak_bwd / G,
                 "peak_alloc_optimizer_GiB": peak_opt / G,
                 "peak_alloc_step_GiB": max(peak_fwd, peak_bwd, peak_opt) / G,
                 "reserved_after_step_GiB": torch.cuda.memory_reserved() / G,
                 "peak_reserved_step_GiB": torch.cuda.max_memory_reserved() / G,
                 "tokens": int(x.numel())}
            rows.append(r)
            print(f"[step {step}{'' if r['measured'] else ' warmup'}] loss={r['loss']:.4f} "
                  f"fwd={fwd:.1f} bwd={bwd:.1f} opt={ostep:.1f} wall={wall:.1f} ms | "
                  f"after-fwd={r['alloc_after_forward_GiB']:.2f} peak={r['peak_alloc_step_GiB']:.2f} "
                  f"reserved={r['reserved_after_step_GiB']:.2f} GiB", flush=True)
            del loss, x
        uninstall()
        import csv
        with open(run.path("steps.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        m = [r for r in rows if r["measured"]]
        keys = [k for k in rows[0] if k.endswith(("_ms", "_GiB"))]
        summary = {k: sum(r[k] for r in m) / len(m) for k in keys}
        summary["max_peak_reserved_GiB_all_steps"] = max(r["peak_reserved_step_GiB"] for r in rows)
        summary["throughput_tokens_per_s_wall"] = a.seq_len / (summary["wall_ms"] / 1000)
        summary["throughput_tokens_per_s_events"] = a.seq_len / (summary["event_total_ms"] / 1000)
        summary["n_warmup_steps_excluded"], summary["n_measured_steps"] = a.warmup, len(m)
        summary["mean_loss_measured"] = sum(r["loss"] for r in m) / len(m)
        if recorder is not None:
            recorder.write_csv(run.path("retention.csv"))
            summary["retention"] = recorder.summary()
        run.finish({"trial": a.trial, "purpose": a.purpose, "model_tag": a.model_tag, "method": a.method,
                    "policy": a.policy, "sparse": a.sparse, "seq_len": a.seq_len, "grad_ckpt": a.grad_ckpt,
                    "inputs": art.meta.get("dataset"), **summary})


if __name__ == "__main__":
    from jrepro.runlog import run_main
    run_main(main)
