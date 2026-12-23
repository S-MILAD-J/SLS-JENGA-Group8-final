import argparse
import datetime as dt
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.hashing import sha256_file  # noqa: E402
from jrepro.runlog import runs_root  # noqa: E402

SKIP_DIRS = {"adapter", "trainer", "__pycache__", "checkpoints"}
SKIP_EXT = (".safetensors", ".bin", ".pth", ".pt", ".npy", ".ckpt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", nargs="*", default=[])
    ap.add_argument("--results", nargs="*", default=[], help="aggregate output directories")
    ap.add_argument("--slurm_logs", default=None)
    ap.add_argument("--data_reports", default=None, help="DATA_ROOT: *.json / *.md reports are collected, not data")
    ap.add_argument("--max_file_mb", type=float, default=20)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    root = runs_root()
    limit = a.max_file_mb * 2**20
    manifest = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "runs_root": root, "included": [],
                "left_on_cluster": [], "run_status_counts": {}}

    def add(z, path, arc):
        if os.path.getsize(path) > limit or path.endswith(SKIP_EXT):
            manifest["left_on_cluster"].append({"path": path, "bytes": os.path.getsize(path),
                                                "sha256": sha256_file(path)})
            return
        z.write(path, arc)
        manifest["included"].append(arc)

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for st in a.stages:
            sd = os.path.join(root, st)
            if not os.path.isdir(sd):
                print(f"skip missing stage {st}")
                continue
            for run in sorted(os.listdir(sd)):
                rd = os.path.join(sd, run)
                try:
                    status = json.load(open(os.path.join(rd, "status.json")))["status"]
                except Exception:
                    status = "unknown"
                manifest["run_status_counts"][status] = manifest["run_status_counts"].get(status, 0) + 1
                for dp, dn, fn in os.walk(rd):
                    big = [d for d in dn if d in SKIP_DIRS]
                    for d in big:
                        for dp2, _, fn2 in os.walk(os.path.join(dp, d)):
                            for f in fn2:
                                p = os.path.join(dp2, f)
                                manifest["left_on_cluster"].append({"path": p, "bytes": os.path.getsize(p),
                                                                    "sha256": sha256_file(p)})
                    dn[:] = [d for d in dn if d not in SKIP_DIRS]
                    for f in fn:
                        p = os.path.join(dp, f)
                        add(z, p, os.path.join("runs", os.path.relpath(p, root)))
        for rdir in a.results:
            for dp, _, fn in os.walk(rdir):
                for f in fn:
                    p = os.path.join(dp, f)
                    add(z, p, os.path.join("results", os.path.basename(os.path.normpath(rdir)), os.path.relpath(p, rdir)))
        if a.slurm_logs and os.path.isdir(a.slurm_logs):
            for f in sorted(os.listdir(a.slurm_logs)):
                p = os.path.join(a.slurm_logs, f)
                if os.path.isfile(p):
                    add(z, p, os.path.join("slurm_logs", f))
        if a.data_reports and os.path.isdir(a.data_reports):
            for dp, _, fn in os.walk(a.data_reports):
                for f in fn:
                    if f.endswith((".json", ".md")):
                        p = os.path.join(dp, f)
                        add(z, p, os.path.join("data_reports", os.path.relpath(p, a.data_reports)))
        z.writestr("COLLECTION_MANIFEST.json", json.dumps(manifest, indent=2))
    print(f"wrote {a.out}: {len(manifest['included'])} files, {len(manifest['left_on_cluster'])} large files left "
          f"on the cluster, run status counts {manifest['run_status_counts']}")


if __name__ == "__main__":
    main()
