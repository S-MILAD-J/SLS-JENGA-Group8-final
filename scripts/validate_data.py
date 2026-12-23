import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.data import TokenArtifact  # noqa: E402


def main():
    bad = 0
    for d in sys.argv[1:]:
        for js in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(js) as f:
                meta = json.load(f)
            if "files" not in meta:
                continue
            try:
                art = TokenArtifact(js, verify=True)
                vocab = (meta.get("tokenizer") or {}).get("len")
                mx = int(np.max(art.stream)) if len(art.stream) else 0
                if vocab and mx >= vocab:
                    raise ValueError(f"token id {mx} >= tokenizer length {vocab}")
                if art.starts is not None:
                    L = meta["chunk_len"]
                    if len(art.starts) and int(art.starts.max()) + L > len(art.stream):
                        raise ValueError("chunk beyond end of stream")
                    if len(art.starts) != meta.get("n_chunks", len(art.starts)):
                        raise ValueError("n_chunks mismatch")
                st = meta.get("composition") or {}
                print(f"OK   {os.path.relpath(js)}: split={meta.get('split')} purpose={meta.get('purpose')} "
                      f"tokens={len(art.stream)} chunks={art.n_chunks()} L={meta.get('chunk_len')} "
                      f"docs/chunk={st.get('docs_per_chunk_mean')}")
            except Exception as e:   # noqa: BLE001
                bad += 1
                print(f"FAIL {js}: {e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
