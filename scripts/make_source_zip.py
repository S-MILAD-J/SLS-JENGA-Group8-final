import argparse
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCL_DIRS = {".git", "runs", "data", "results", "__pycache__", ".pytest_cache", "logs", "slurm_logs"}
EXCL_FILES = {"cluster.env"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="jenga-sls-repro")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n = 0
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, dn, fn in os.walk(ROOT):
            dn[:] = sorted(d for d in dn if d not in EXCL_DIRS)
            for f in sorted(fn):
                p = os.path.join(dp, f)
                if f in EXCL_FILES or f.endswith((".pyc", ".zip")) or os.path.getsize(p) > 2 * 2**20:
                    continue
                if os.path.abspath(p) == os.path.abspath(a.out):
                    continue
                z.write(p, os.path.join(a.prefix, os.path.relpath(p, ROOT)))
                n += 1
    print(f"wrote {a.out} ({n} files)")


if __name__ == "__main__":
    main()
