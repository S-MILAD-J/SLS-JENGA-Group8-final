import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.data import save_artifact, tokenizer_identity  # noqa: E402
from jrepro.hashing import sha256_file, sha256_tree  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rp_dir", required=True)
    ap.add_argument("--lengths", default="4096,8192")
    ap.add_argument("--n_docs", type=int, default=1000)
    ap.add_argument("--num_shards", type=int, default=4, help="authors: num_proc=4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import datasets
    from transformers import AutoTokenizer
    ds = datasets.load_dataset(a.rp_dir, trust_remote_code=True)["train"].select(range(a.n_docs))
    texts = ds["text"]
    out = os.path.join(a.out, a.tag)
    os.makedirs(out, exist_ok=True)
    rp_hash, rp_files = sha256_tree(a.rp_dir, suffixes=(".py", ".jsonl", ".json", ".txt", ".gz", ".zst", ".parquet"))
    for L in [int(x) for x in a.lengths.split(",")]:

        tok = AutoTokenizer.from_pretrained(a.tokenizer, model_max_length=L, use_fast=True)
        special = {}
        if tok.pad_token is None:
            special["pad_token"] = "[PAD]"
        if tok.cls_token is None:
            special["cls_token"] = "<<BEGIN>>"
        if tok.sep_token is None:
            special["sep_token"] = "<<END>>"
        special["additional_special_tokens"] = ["[INST]", "[/INST]"]
        tok.add_special_tokens(special)
        per = int(np.ceil(len(texts) / a.num_shards))
        streams, starts, docs, pos = [], [], [], 0
        for sh in range(a.num_shards):
            part = texts[sh * per:(sh + 1) * per]
            ids = np.asarray(tok(tok.eos_token.join(part), truncation=False)["input_ids"], dtype=np.int64)
            n_full = len(ids) // L
            streams.append(ids)
            starts.extend(pos + np.arange(n_full) * L)
            docs.append((sh, pos, pos + len(ids)))
            pos += len(ids)
        stream = np.concatenate(streams).astype(np.uint16)
        meta = {"dataset": "togethercomputer/RedPajama-Data-1T-Sample (authors' local copy)",
                "dataset_revision": f"local tree sha256 {rp_hash} ({rp_files} files)", "split": "train",
                "purpose": "memory-timing-benchmark (original reproduction)", "chunk_len": L,
                "n_chunks": len(starts), "tokenizer_tag": a.tag, "tokenizer": tokenizer_identity(tok),
                "selection": f"first {a.n_docs} documents, {a.num_shards} contiguous shards, eos.join per shard, "
                             "BOS added by the tokenizer, full chunks only (padded tail dropped)",
                "selection_seed": None, "docs_semantics": "rows are SHARDS (shard_index, start, end), not documents",
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "script_sha256": sha256_file(os.path.abspath(__file__))}
        save_artifact(out, f"redpajama_bench_L{L}", stream, np.asarray(docs, dtype=np.int64), meta,
                      np.asarray(starts, dtype=np.int64))
        print(f"[rp] L={L}: {len(starts)} full chunks, {len(stream)} tokens")


if __name__ == "__main__":
    main()
