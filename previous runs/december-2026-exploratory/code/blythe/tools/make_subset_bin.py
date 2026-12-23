import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("inp"); p.add_argument("out")
p.add_argument("--tokens", type=int, default=2_000_000)
a = p.parse_args()
data = np.memmap(a.inp, dtype=np.uint16, mode="r")
np.array(data[: a.tokens]).tofile(a.out)
print(f"{a.inp}: {len(data):,} tokens -> wrote first {min(a.tokens, len(data)):,} to {a.out}")
