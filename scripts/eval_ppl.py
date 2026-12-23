import argparse
import importlib.util
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_authors_ppl_module(upstream):
    p = os.path.join(upstream, "src", "experiment", "end2end", "accuracy", "ppl.py")
    spec = importlib.util.spec_from_file_location("authors_ppl", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--name", required=True, help="e.g. released-jenga-8k / ft-adaptive-seed42")
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (omit with --no_adapter)")
    ap.add_argument("--no_adapter", action="store_true", help="base model only (reference point)")
    ap.add_argument("--adapter_origin", choices=["released", "finetuned", "none"], required=True)
    ap.add_argument("--adapter_run", default=None, help="experiment dir of the fine-tuning run (finetuned only)")
    ap.add_argument("--data", required=True, help="token artefact .json (or raw .bin with --raw_bin)")
    ap.add_argument("--raw_bin", action="store_true", help="--data is a raw uint16 .bin (authors' full PG19 file)")
    ap.add_argument("--seq_len", type=int, required=True)
    ap.add_argument("--stride", type=int, default=10240, help="authors: sliding_window=10240")
    ap.add_argument("--max_tokens", type=int, default=0,
                    help="smoke tests only: use the first N tokens of the stream (0 = all; recorded)")
    a = ap.parse_args()
    if bool(a.adapter) == bool(a.no_adapter):
        sys.exit("give exactly one of --adapter / --no_adapter")

    from jrepro.upstream import ensure_importable, verify_upstream
    up = ensure_importable()
    from jrepro.runlog import Run, read_run

    cfg = vars(a).copy()
    cfg["protocol"] = "authors-ppl.py" if a.stride == 10240 else f"DEVIATION: stride {a.stride} (authors 10240)"
    with Run(stage=a.stage, name=f"{a.name}-L{a.seq_len}", config=cfg) as run:
        import numpy as np
        import torch
        from jrepro.checkpoints import verify_adapter_loaded
        from jrepro.data import TokenArtifact
        from jrepro.hashing import sha256_file
        from jrepro.models import LLAMA_TARGETS

        run.update_manifest(upstream=verify_upstream())
        ppl, ppl_path = load_authors_ppl_module(up)
        run.update_manifest(authors_ppl_py_sha256=sha256_file(ppl_path))
        if a.raw_bin:
            data = np.memmap(a.data, dtype=np.uint16, mode="r")
            run.update_manifest(inputs={"raw_bin": os.path.realpath(a.data), "sha256": sha256_file(a.data),
                                        "n_tokens": int(len(data))})
        else:
            art = TokenArtifact(a.data)
            data = art.stream
            run.update_manifest(inputs=art.identity())
        if a.adapter_origin == "finetuned" and a.adapter_run:
            src = read_run(a.adapter_run)
            if src.get("status", {}).get("status") != "completed":
                raise RuntimeError(f"fine-tuning run {a.adapter_run} is not 'completed'")
            run.update_manifest(adapter_run={"dir": a.adapter_run, "experiment_id": src["manifest"]["experiment_id"]})


        device = "cuda:0"
        seed = 2
        torch.cuda.set_device(device)
        torch.manual_seed(seed)
        import random
        random.seed(seed)
        np.random.seed(seed)
        config = ppl.get_llama_baseline(model_name=a.base_model, flash_attention=True)
        config = ppl.set_RoPE(config, a.seq_len)
        model = ppl.LlamaForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.bfloat16, config=config)
        tokenizer = ppl.AutoTokenizer.from_pretrained(a.base_model, model_max_length=a.seq_len,
                                                      padding_size="right", use_fast=True)
        special = {}
        if tokenizer.pad_token is None:
            special["pad_token"] = ppl.DEFAULT_PAD_TOKEN
        if tokenizer.eos_token is None:
            special["eos_token"] = ppl.DEFAULT_EOS_TOKEN
        if tokenizer.bos_token is None:
            special["bos_token"] = ppl.DEFAULT_BOS_TOKEN
        if tokenizer.unk_token is None:
            special["unk_token"] = ppl.DEFAULT_UNK_TOKEN
        if tokenizer.cls_token is None:
            special["cls_token"] = ppl.BEGIN_TOKEN
        if tokenizer.sep_token is None:
            special["sep_token"] = ppl.END_TOKEN
        special["additional_special_tokens"] = ["[INST]", "[/INST]"]
        ppl.smart_tokenizer_and_embedding_resize(special_tokens_dict=special, tokenizer=tokenizer, model=model)
        adapter_rep = None
        if a.adapter:
            model = ppl.PeftModel.from_pretrained(model, a.adapter, device_map="auto", torch_dtype=torch.float16)
            adapter_rep = verify_adapter_loaded(model, a.adapter, expected_targets=LLAMA_TARGETS)
        run.update_manifest(adapter=adapter_rep, rope_scaling=getattr(config, "rope_scaling", None))

        if a.max_tokens:
            if "smoke" not in a.stage:
                raise ValueError("--max_tokens is for smoke stages only")
            data = data[:a.max_tokens]
        n = len(data)
        all_ix = list(range(0, n - a.seq_len, a.stride))
        all_ix.pop()
        stats = ppl.evaluate(model, {"val": data}, 1, device, a.seq_len, sliding_window=a.stride)
        per_chunk = stats.pop("val_perplexity_per_chunk")
        loss = stats["val_loss"]
        res = {"val_loss": loss, "ppl_authors_formula": stats["val_perplexity"], "ppl_exp": math.exp(loss),
               "val_acc": stats["val_acc"], "n_windows": len(all_ix), "tokens_scored": len(all_ix) * a.seq_len,
               "tokens_in_stream": int(n), "seq_len": a.seq_len, "stride": a.stride,
               "per_part_ppl": [float(x) for x in per_chunk.flatten().tolist()],
               "adapter_origin": a.adapter_origin, "adapter": os.path.realpath(a.adapter) if a.adapter else None}
        print(f"[ppl] {a.name} L={a.seq_len}: loss={loss:.5f} ppl={res['ppl_exp']:.4f} "
              f"(authors' formula {res['ppl_authors_formula']:.4f}) windows={len(all_ix)}")
        run.finish(res)


if __name__ == "__main__":
    from jrepro.runlog import run_main
    run_main(main)
