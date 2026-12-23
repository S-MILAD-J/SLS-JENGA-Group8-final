import json
import os

import numpy as np

from .hashing import sha256_file

UINT16_MAX = 65535


def tokenizer_identity(tok):
    import transformers
    ident = {"class": type(tok).__name__, "name_or_path": getattr(tok, "name_or_path", None),
             "vocab_size": tok.vocab_size, "len": len(tok), "bos_token_id": tok.bos_token_id,
             "eos_token_id": tok.eos_token_id, "transformers": transformers.__version__}
    try:
        import tokenizers
        ident["tokenizers"] = tokenizers.__version__
    except Exception:
        pass
    for fn in ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt", "tokenizer_config.json"):
        p = os.path.join(str(ident["name_or_path"] or ""), fn)
        if os.path.exists(p):
            ident[f"sha256_{fn}"] = sha256_file(p)
    return ident


def tokenize_docs(tok, texts, batch_size=256, progress_every=20000):
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok([t or "" for t in texts[i:i + batch_size]], add_special_tokens=False)["input_ids"]
        for ids in enc:
            a = np.asarray(ids, dtype=np.int64)
            if a.size and a.max() > UINT16_MAX:
                raise ValueError("token id does not fit uint16")
            out.append(a.astype(np.uint16))
        if progress_every and (i // batch_size) % max(1, progress_every // batch_size) == 0:
            print(f"  tokenized {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return out


def build_stream(doc_token_lists, doc_indices, bos_id, eos_id, max_tokens=None):
    parts, docs, pos = [np.array([bos_id], dtype=np.int64)], [], 1
    for di, ids in zip(doc_indices, doc_token_lists):
        a = np.concatenate([np.asarray(ids, dtype=np.int64), np.array([eos_id], dtype=np.int64)])
        docs.append((di, pos, pos + len(ids)))
        parts.append(a)
        pos += len(a)
        if max_tokens is not None and pos >= max_tokens:
            break
    stream = np.concatenate(parts)
    if stream.max(initial=0) > UINT16_MAX:
        raise ValueError("token id does not fit uint16")
    return stream.astype(np.uint16), np.asarray(docs, dtype=np.int64).reshape(-1, 3)


def chunk_starts(n_tokens, L, n_chunks=None, offset=0):
    n = (n_tokens - offset) // L
    if n_chunks is not None:
        if n < n_chunks:
            raise ValueError(f"stream has only {n} full chunks of {L}, need {n_chunks}")
        n = n_chunks
    return offset + np.arange(n, dtype=np.int64) * L


def chunk_composition(docs, starts, L):
    d_start, d_end = docs[:, 1], docs[:, 2]
    res = []
    for s in starts:
        e = s + L
        i0 = np.searchsorted(d_end, s, side="right")
        i1 = np.searchsorted(d_start, e, side="left")
        segs = [min(e, d_end[i]) - max(s, d_start[i]) for i in range(i0, i1)]
        segs = [x for x in segs if x > 0]
        largest = max(segs) if segs else 0
        res.append((len(segs), largest / L, len(segs) == 1 and largest == L))
    n_docs = np.array([r[0] for r in res])
    big = np.array([r[1] for r in res])
    single = np.array([r[2] for r in res])
    return {
        "n_chunks": int(len(res)),
        "chunk_len": int(L),
        "docs_per_chunk_mean": float(n_docs.mean()) if len(res) else None,
        "docs_per_chunk_max": int(n_docs.max()) if len(res) else None,
        "docs_per_chunk_hist": {str(k): int((n_docs == k).sum()) for k in sorted(set(n_docs.tolist()))},
        "largest_single_doc_share_mean": float(big.mean()) if len(res) else None,
        "largest_single_doc_share_median": float(np.median(big)) if len(res) else None,
        "chunks_entirely_inside_one_document": int(single.sum()),
        "chunks_entirely_inside_one_document_frac": float(single.mean()) if len(res) else None,
        "chunks_with_largest_doc_share_ge_0.5_frac": float((big >= 0.5).mean()) if len(res) else None,
    }


def length_stats(lengths):
    a = np.asarray(lengths, dtype=np.int64)
    if a.size == 0:
        return {"n_docs": 0}
    q = np.percentile(a, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {
        "n_docs": int(a.size), "n_tokens": int(a.sum()), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": int(a.min()), "max": int(a.max()),
        "percentiles": {p: float(v) for p, v in zip(["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"], q)},
        "frac_docs_gt_4096": float((a > 4096).mean()), "frac_docs_gt_8192": float((a > 8192).mean()),
        "frac_tokens_in_docs_gt_4096": float(a[a > 4096].sum() / a.sum()),
        "frac_tokens_in_docs_gt_8192": float(a[a > 8192].sum() / a.sum()),
        "histogram_edges": [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 10**9],
        "histogram_counts": np.histogram(a, bins=[0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 10**9])[0].tolist(),
    }


def save_artifact(out_dir, name, stream, docs, meta, starts=None):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    for ext in (".tokens.bin", ".docs.npy", ".chunks.npy", ".json"):
        if os.path.exists(base + ext):
            raise FileExistsError(f"{base + ext} exists; data artefacts are never overwritten "
                                  "(use a new --out directory)")
    stream.tofile(base + ".tokens.bin")
    np.save(base + ".docs.npy", docs)
    files = {"tokens.bin": base + ".tokens.bin", "docs.npy": base + ".docs.npy"}
    if starts is not None:
        np.save(base + ".chunks.npy", starts)
        files["chunks.npy"] = base + ".chunks.npy"
    meta = dict(meta)
    meta["n_tokens"] = int(stream.size)
    meta["n_docs"] = int(docs.shape[0])
    meta["files"] = {k: {"path": os.path.basename(v), "sha256": sha256_file(v), "bytes": os.path.getsize(v)}
                     for k, v in files.items()}
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    return base + ".json"


class TokenArtifact:
    """Read-only access to a prepared artefact, with checksum verification."""

    def __init__(self, json_path, verify=True):
        self.json_path = os.path.abspath(json_path)
        with open(json_path) as f:
            self.meta = json.load(f)
        d = os.path.dirname(self.json_path)
        if verify:
            for k, v in self.meta["files"].items():
                p = os.path.join(d, v["path"])
                h = sha256_file(p)
                if h != v["sha256"]:
                    raise RuntimeError(f"checksum mismatch for {p}: {h} != {v['sha256']}")
        self.stream = np.memmap(os.path.join(d, self.meta["files"]["tokens.bin"]["path"]), dtype=np.uint16, mode="r")
        self.docs = np.load(os.path.join(d, self.meta["files"]["docs.npy"]["path"]))
        cp = self.meta["files"].get("chunks.npy")
        self.starts = np.load(os.path.join(d, cp["path"])) if cp else None

    def identity(self):
        return {"artifact": os.path.basename(self.json_path), "json_sha256": sha256_file(self.json_path),
                "tokens_sha256": self.meta["files"]["tokens.bin"]["sha256"],
                **{k: self.meta.get(k) for k in ("dataset", "dataset_config", "dataset_revision", "split", "purpose",
                                                  "tokenizer_tag", "chunk_len", "selection_seed", "n_tokens")}}

    def chunk(self, i, L=None):
        L = L or self.meta["chunk_len"]
        s = int(self.starts[i])
        return np.asarray(self.stream[s:s + L], dtype=np.int64)

    def n_chunks(self):
        return 0 if self.starts is None else int(len(self.starts))
