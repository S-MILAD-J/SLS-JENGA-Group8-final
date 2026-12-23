import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s5_finetune_pubmed")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--predictor_dir", default=None)
    ap.add_argument("--train_data", required=True, help="pubmed_train_ft_L<seq>.json")
    ap.add_argument("--method", choices=["lora", "jenga"], required=True)
    ap.add_argument("--policy", choices=["fixed", "adaptive", "gradual", "linear"], default="fixed")
    ap.add_argument("--sparse", type=float, default=0.4)
    ap.add_argument("--sparse_from_calibration", default=None, help="calibration run dir -> matched sparse")
    ap.add_argument("--coverage", type=float, default=0.9)
    ap.add_argument("--min_frac", type=float, default=0.2)
    ap.add_argument("--max_frac", type=float, default=0.8)
    ap.add_argument("--jenga_mlp_mode", default="memory-script", choices=["memory-script", "time-script"])
    ap.add_argument("--seq_len", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--fallback_note", default=None, help="set by the job when the 4096 fallback is used")
    ap.add_argument("--smoke", action="store_true", help="short smoke test; stage forced to s5_smoke")
    a = ap.parse_args()
    if a.smoke:
        a.stage = "s5_smoke"

    from jrepro.upstream import ensure_importable, verify_upstream
    ensure_importable()
    from jrepro.runlog import Run, read_run

    matched = None
    if a.sparse_from_calibration:
        cal = read_run(a.sparse_from_calibration)
        if cal.get("status", {}).get("status") != "completed":
            raise SystemExit(f"calibration run {a.sparse_from_calibration} is not completed")
        if cal["metrics"]["seq_len"] != a.seq_len:
            raise SystemExit("calibration seq_len differs from fine-tuning seq_len")
        a.sparse = cal["metrics"]["matched_sparse"]
        matched = {"calibration_run": cal["manifest"]["experiment_id"], "dir": a.sparse_from_calibration,
                   "matched_sparse": a.sparse, "matched_kept_blocks": cal["metrics"]["matched_kept_blocks"],
                   "adaptive_mean_kept_blocks_on_validation": cal["metrics"]["adaptive_mean_kept_blocks"]}
    if a.method == "lora" and (a.policy != "fixed" or matched):
        raise SystemExit("policies only apply to --method jenga")

    if a.method == "lora":
        label = "lora"
    elif a.policy == "fixed" and matched:
        label = "jenga-fixed-matched"
    elif a.policy == "fixed":
        label = "jenga-fixed" + ("" if abs(a.sparse - 0.4) < 1e-12 else f"-s{a.sparse:.4f}")
    else:
        label = f"jenga-{a.policy}"
    cfg = vars(a).copy()
    cfg.update(label=label, batch_size=1, grad_accum=1, scheduler="constant_with_warmup",
               adam_betas=[0.9, 0.95], weight_decay=0.0, max_grad_norm=1.0, precision="bf16",
               gradient_checkpointing=not a.no_grad_ckpt, lora={"r": 8, "alpha": 16, "dropout": 0,
                                                               "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
               matched=matched)

    with Run(stage=a.stage, name=f"{label}-L{a.seq_len}-seed{a.seed}", config=cfg) as run:
        import numpy as np
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments
        from jrepro.checkpoints import predictor_state_hash
        from jrepro.data import TokenArtifact
        from jrepro.models import build_llama
        from jrepro.retention import RetentionRecorder
        from jrepro.selection import install, make_policy, uninstall

        run.update_manifest(upstream=verify_upstream())
        art = TokenArtifact(a.train_data)
        if art.meta.get("split") != "train" or art.meta["chunk_len"] != a.seq_len:
            raise ValueError("train_data must be a train-split artefact with chunk_len == seq_len")
        steps = 5 if a.smoke else a.steps
        if art.n_chunks() < a.steps:
            raise ValueError(f"artefact has {art.n_chunks()} chunks < {a.steps}")
        order = np.random.default_rng(a.seed).permutation(a.steps)[:steps].tolist()
        order_hash = hashlib.sha256(json.dumps(order).encode()).hexdigest()
        run.update_manifest(inputs=art.identity(), sample_order=order, sample_order_sha256=order_hash,
                            token_budget=steps * a.seq_len)

        policy = make_policy(a.policy, coverage=a.coverage, min_frac=a.min_frac, max_frac=a.max_frac) \
            if a.method == "jenga" else None
        recorder = RetentionRecorder(policy) if a.method == "jenga" else None
        if a.method == "jenga":
            install(policy, recorder)
        model, tok, info = build_llama(a.method, a.model_path, a.seq_len, predictor_dir=a.predictor_dir,
                                       jenga_mlp_mode=a.jenga_mlp_mode, sparse=a.sparse, seed=a.seed,
                                       lora_seed=a.seed)
        run.update_manifest(model=info, policy=(policy.describe() if policy else
                                                ({"policy": "fixed (authors' rule)", "sparse": a.sparse}
                                                 if a.method == "jenga" else None)))
        pred_hash_before = predictor_state_hash(model) if a.method == "jenga" else None

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(order)

            def __getitem__(self, i):
                return {"input_ids": torch.from_numpy(art.chunk(order[i]))}

        def collate(b):
            x = torch.stack([e["input_ids"] for e in b])
            return {"input_ids": x, "labels": x.clone()}

        class SeqTrainer(Trainer):
            def _get_train_sampler(self):
                return torch.utils.data.SequentialSampler(self.train_dataset)

        class Rec(TrainerCallback):
            def __init__(self):
                self.t, self.times = None, []

            def on_step_begin(self, args, state, control, **kw):
                if recorder is not None:
                    recorder.begin_step(state.global_step)
                torch.cuda.synchronize()
                self.t = time.perf_counter()

            def on_step_end(self, args, state, control, **kw):
                torch.cuda.synchronize()
                self.times.append(time.perf_counter() - self.t)

        if not a.no_grad_ckpt:
            model.config.use_cache = False
            model.enable_input_require_grads()
        targs = TrainingArguments(
            output_dir=run.path("trainer"), max_steps=steps, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, learning_rate=a.lr, warmup_steps=a.warmup,
            lr_scheduler_type="constant_with_warmup", adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.0,
            max_grad_norm=1.0, bf16=True, gradient_checkpointing=not a.no_grad_ckpt, logging_steps=1,
            save_strategy="no", report_to="none", seed=a.seed, data_seed=a.seed, remove_unused_columns=False,
            dataloader_num_workers=0, optim="adamw_torch")
        rec = Rec()
        trainer = SeqTrainer(model=model, args=targs, train_dataset=DS(), data_collator=collate, callbacks=[rec])
        torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        uninstall()
        if a.method == "jenga":
            after = predictor_state_hash(model)
            if after != pred_hash_before:
                raise RuntimeError("predictor parameters changed during fine-tuning (must stay frozen)")
        adapter_dir = run.path("adapter")
        model.save_pretrained(adapter_dir, save_embedding_layers=False)
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        with open(run.path("train_loss.json"), "w") as f:
            json.dump({"step_loss": losses, "step_time_s": rec.times}, f)
        steady = rec.times[5:] or rec.times
        metrics = {
            "label": label, "seed": a.seed, "seq_len": a.seq_len, "steps": len(rec.times), "policy": a.policy,
            "sparse": a.sparse if a.method == "jenga" else None, "final_train_loss_mean": result.training_loss,
            "last_step_loss": losses[-1] if losses else None,
            "mean_loss_last_50": float(np.mean(losses[-50:])) if losses else None,
            "mean_step_time_s_excl_first5": float(np.mean(steady)),
            "finetune_peak_alloc_GiB_gradckpt": torch.cuda.max_memory_allocated() / 2**30,
            "finetune_peak_reserved_GiB_gradckpt": torch.cuda.max_memory_reserved() / 2**30,
            "train_runtime_s": result.metrics.get("train_runtime"), "adapter_dir": adapter_dir,
            "lora_init_sha256": info["lora_init_sha256"], "sample_order_sha256": order_hash,
            "predictor_sha256": (info.get("predictor") or {}).get("predictor_pth_sha256"),
            "predictor_unchanged_after_training": True if a.method == "jenga" else None,
            "fallback_note": a.fallback_note,
        }
        if recorder is not None:
            recorder.write_csv(run.path("retention.csv"))
            metrics["retention"] = recorder.summary(a.min_frac, a.max_frac)
        run.finish(metrics)
        print(json.dumps({k: v for k, v in metrics.items() if k != "retention"}, indent=2))


if __name__ == "__main__":
    from jrepro.runlog import run_main
    run_main(main)
