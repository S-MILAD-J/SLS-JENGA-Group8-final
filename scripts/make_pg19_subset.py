import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.data import save_artifact  # noqa: E402
from jrepro.hashing import sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tokens", type=int, default=2_000_000, help="0 = full file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="llama2")
    a = ap.parse_args()
    src = np.memmap(a.src, dtype=np.uint16, mode="r")
    n = len(src) if a.tokens == 0 else a.tokens
    if n > len(src):
        raise ValueError(f"source has only {len(src)} tokens")
    stream = np.array(src[:n], dtype=np.uint16)
    name = "pg19_test_full" if a.tokens == 0 else f"pg19_test_first{n}"
    meta = {"dataset": "PG19 test (authors' dataset/PPL/test_pg19.bin)", "dataset_revision":
            f"source sha256 {sha256_file(a.src)}", "source_tokens": int(len(src)), "split": "test",
            "purpose": "perplexity", "selection": f"first {n} tokens of the authors' file", "selection_seed": None,
            "tokenizer_tag": a.tag, "chunk_len": None, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    save_artifact(os.path.join(a.out, a.tag), name, stream, np.zeros((0, 3), dtype=np.int64), meta)
    print(f"[pg19] wrote {name}: {n} of {len(src)} tokens")


if __name__ == "__main__":
    main()
