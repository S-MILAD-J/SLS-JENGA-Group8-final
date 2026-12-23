import argparse
import os
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    errors, warnings = [], []
    print(f"[preflight] python {sys.version.split()[0]} at {sys.executable}")
    if sys.version_info[:2] not in ((3, 10), (3, 11)):
        errors.append(f"Python {sys.version_info[0]}.{sys.version_info[1]} (need 3.10 or 3.11)")
    try:
        import torch
        print(f"[preflight] torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    except Exception as e:      # noqa: BLE001
        print(f"FATAL[preflight]: cannot import torch: {e}", file=sys.stderr)
        sys.exit(4)
    mod = os.environ.get("CUDA_MODULE", "")
    m = re.search(r"(\d+)\.(\d+)", mod)
    if torch.version.cuda and m:
        tmaj, tmin = torch.version.cuda.split(".")[:2]
        if tmaj != m.group(1):
            errors.append(f"CUDA module {mod} (major {m.group(1)}) does not match torch's CUDA {torch.version.cuda}")
        elif tmin != m.group(2):
            warnings.append(f"CUDA module {mod} vs torch CUDA {torch.version.cuda}: minor versions differ")
    elif not torch.version.cuda:
        errors.append("torch is a CPU-only build")
    for name in ("transformers", "peft", "accelerate", "datasets", "numpy"):
        try:
            mm = __import__(name)
            print(f"[preflight] {name} {getattr(mm, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"cannot import {name}: {e}")
    if a.gpu:
        if not torch.cuda.is_available():
            errors.append("no CUDA device visible (check --gres and CUDA_VISIBLE_DEVICES)")
        else:
            p = torch.cuda.get_device_properties(0)
            print(f"[preflight] GPU {p.name}, {p.total_memory / 2**30:.1f} GiB")
            try:
                x = torch.ones(1024, 1024, device="cuda", dtype=torch.bfloat16)
                float((x @ x).sum())
            except Exception as e:  # noqa: BLE001
                errors.append(f"CUDA matmul failed: {e}")
        for name in ("flash_attn", "bitsandbytes"):
            try:
                mm = __import__(name)
                print(f"[preflight] {name} {getattr(mm, '__version__', '?')}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"cannot import {name} (CUDA libraries missing? is {mod or 'the CUDA module'} loaded?): {e}")
    for w in warnings:
        print(f"WARNING[preflight]: {w}")
    if errors:
        for e in errors:
            print(f"FATAL[preflight]: {e}", file=sys.stderr)
        sys.exit(4)
    print("[preflight] OK")


if __name__ == "__main__":
    main()
