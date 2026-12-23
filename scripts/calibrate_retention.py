import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s5_calibration")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--predictor_dir", required=True)
    ap.add_argument("--data", required=True, help="pubmed_val_calib_L<seq>.json")
    ap.add_argument("--seq_len", type=int, required=True)
    ap.add_argument("--n_chunks", type=int, default=64)
    ap.add_argument("--coverage", type=float, default=0.9)
    ap.add_argument("--min_frac", type=float, default=0.2)
    ap.add_argument("--max_frac", type=float, default=0.8)
    a = ap.parse_args()

    from jrepro.upstream import ensure_importable, verify_upstream
    ensure_importable()
    from jrepro.runlog import Run

    with Run(stage=a.stage, name=f"adaptive-cov{a.coverage}-L{a.seq_len}", config=vars(a)) as run:
        import torch
        from jrepro.data import TokenArtifact
        from jrepro.models import build_llama
        from jrepro.retention import RetentionRecorder
        from jrepro.selection import AdaptivePolicy, install, matched_sparse, uninstall

        run.update_manifest(upstream=verify_upstream())
        art = TokenArtifact(a.data)
        if art.meta.get("split") != "validation":
            raise ValueError("calibration must use the validation split")
        if art.meta["chunk_len"] != a.seq_len:
            raise ValueError("chunk_len != seq_len")
        run.update_manifest(inputs=art.identity())
        pol = AdaptivePolicy(a.coverage, a.min_frac, a.max_frac)
        rec = RetentionRecorder(pol)
        install(pol, rec)
        model, tok, info = build_llama("jenga", a.model_path, a.seq_len, predictor_dir=a.predictor_dir,
                                       with_lora=False)
        run.update_manifest(model=info, policy=pol.describe())
        model.cuda().eval()
        losses = []
        n = min(a.n_chunks, art.n_chunks())
        with torch.no_grad():
            for i in range(n):
                rec.begin_step(i)
                x = torch.from_numpy(art.chunk(i)).view(1, -1).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=x, labels=x)
                losses.append(float(out.loss))
                if i % 8 == 0:
                    print(f"[calib] chunk {i}/{n} loss={losses[-1]:.4f}", flush=True)
        uninstall()
        rec.write_csv(run.path("retention.csv"))
        summ = rec.summary(a.min_frac, a.max_frac)
        n_blocks = a.seq_len // 64
        s, k = matched_sparse(summ["mean_kept_blocks"], n_blocks)
        fixed_k = int(n_blocks * 0.4)
        run.finish({"n_chunks": n, "seq_len": a.seq_len, "n_blocks": n_blocks, "adaptive": summ,
                    "adaptive_mean_kept_blocks": summ["mean_kept_blocks"],
                    "adaptive_mean_retention": summ["mean_retention"],
                    "matched_kept_blocks": k, "matched_sparse": s, "matched_retention": k / n_blocks,
                    "original_fixed_kept_blocks": fixed_k, "original_fixed_retention": fixed_k / n_blocks,
                    "mean_loss_no_adapter": sum(losses) / len(losses)})
        print(f"[calib] adaptive mean kept {summ['mean_kept_blocks']:.2f}/{n_blocks} blocks "
              f"({summ['mean_retention']:.3f}) -> matched fixed: {k} blocks, config.sparse={s:.6f}")


if __name__ == "__main__":
    from jrepro.runlog import run_main
    run_main(main)
