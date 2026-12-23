import argparse
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--tokenizer", default="checkpoints/opt-1.3b")
p.add_argument("--n_books", type=int, default=20)
p.add_argument("--out", default="blythe/data/pg19_test_opt.bin")
a = p.parse_args()

ds = load_dataset("emozilla/pg19-test")
split = "test" if "test" in ds else list(ds.keys())[0]
books = ds[split].select(range(min(a.n_books, len(ds[split]))))
tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
tok.model_max_length = 10**9

ids = []
for b in books:
    ids.extend(tok(b["text"], add_special_tokens=False)["input_ids"])
    ids.append(tok.eos_token_id)
arr = np.array(ids, dtype=np.uint16)
assert arr.max() < 65535
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
arr.tofile(a.out)
print(f"wrote {len(arr):,} tokens from {len(books)} books to {a.out}")
