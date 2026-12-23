import argparse
import datetime as dt
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.hashing import sha256_file  # noqa: E402

REPO = "ccdv/pubmed-summarization"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="section")
    ap.add_argument("--revision", default="refs/convert/parquet")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    import huggingface_hub
    api = HfApi()
    info = api.dataset_info(REPO, revision=a.revision)
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=info.sha)
                   if f.endswith(".parquet") and f.split("/")[0] == a.config)
    if not files:
        sys.exit(f"no parquet files for config {a.config} at {a.revision} ({info.sha})")
    dest = os.path.join(a.out, info.sha)
    if os.path.exists(os.path.join(dest, "SOURCE.json")):
        print(f"already downloaded: {dest}")
        return
    rec = []
    for f in files:
        p = hf_hub_download(REPO, f, repo_type="dataset", revision=info.sha)
        tgt = os.path.join(dest, f)
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        shutil.copyfile(p, tgt)
        rec.append({"path": f, "sha256": sha256_file(tgt), "bytes": os.path.getsize(tgt)})
        print(f"  {f}  {rec[-1]['bytes']:,} bytes")
    with open(os.path.join(dest, "SOURCE.json"), "w") as fh:
        json.dump({"repo": REPO, "repo_type": "dataset", "config": a.config, "requested_revision": a.revision,
                   "resolved_sha": info.sha, "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "huggingface_hub": huggingface_hub.__version__, "files": rec}, fh, indent=2)
    print(f"done -> {dest}  (pass --local_root {dest} to prep_pubmed.py)")


if __name__ == "__main__":
    main()
