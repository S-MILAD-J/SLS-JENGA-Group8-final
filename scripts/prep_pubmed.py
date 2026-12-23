import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.data import (build_stream, chunk_composition, chunk_starts, length_stats, save_artifact,  # noqa: E402
                         tokenize_docs, tokenizer_identity)
from jrepro.hashing import sha256_file  # noqa: E402

REPO = "ccdv/pubmed-summarization"
SPLITS = ("train", "validation", "test")





def _split_of(path):
    p = path.lower()
    for s in ("validation", "train", "test"):
        if f"/{s}/" in p or f"-{s}." in p or f"-{s}-" in p or f"/{s}-" in p or p.endswith(f"{s}.parquet") \
                or f"_{s}." in p:
            return s
    return None


def load_parquet_branch(config, revision, cache_dir):
    """Download the Hub's auto-converted parquet files (no remote code is executed)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.dataset_info(REPO, revision=revision)
    files = [f for f in api.list_repo_files(REPO, repo_type="dataset", revision=revision)
             if f.endswith(".parquet") and f.split("/")[0] == config]
    if not files:
        raise RuntimeError(f"no parquet files for config '{config}' at revision {revision}")
    by_split = {s: [] for s in SPLITS}
    for f in sorted(files):
        s = _split_of("/" + f)
        if s:
            by_split[s].append(f)
    local = {s: [hf_hub_download(REPO, f, repo_type="dataset", revision=info.sha, cache_dir=cache_dir)
                 for f in fs] for s, fs in by_split.items()}
    src = {"source": "hub-parquet", "requested_revision": revision, "resolved_sha": info.sha,
           "files": {s: [{"path": f, "sha256": sha256_file(p)} for f, p in zip(by_split[s], local[s])]
                     for s in SPLITS}}
    return local, src


def load_local_parquet(root, config):
    import glob
    files = sorted(glob.glob(os.path.join(root, config, "**", "*.parquet"), recursive=True))
    by_split = {s: [f for f in files if _split_of(f.replace(os.sep, "/")) == s] for s in SPLITS}
    sha = None
    sj = os.path.join(root, "SOURCE.json")
    if os.path.exists(sj):
        with open(sj) as fh:
            source = json.load(fh)
        sha = source.get("resolved_sha")
        want = {r["path"]: r["sha256"] for r in source.get("files", [])}
        for f in files:
            rel = os.path.relpath(f, root).replace(os.sep, "/")
            if rel in want and sha256_file(f) != want[rel]:
                raise RuntimeError(f"checksum mismatch for {f} (vs SOURCE.json)")
    src = {"source": "local-parquet", "root": os.path.abspath(root), "resolved_sha": sha,
           "files": {s: [{"path": os.path.relpath(f, root), "sha256": sha256_file(f)} for f in fs]
                     for s, fs in by_split.items()}}
    return by_split, src


def read_split(paths):
    import pyarrow.parquet as pq
    ids, arts = [], []
    for p in paths:
        t = pq.read_table(p, columns=None)
        cols = t.column_names
        if "article" not in cols:
            raise RuntimeError(f"{p} has no 'article' column (columns: {cols})")
        arts.extend(t.column("article").to_pylist())
        ids.extend(t.column("id").to_pylist() if "id" in cols else [None] * t.num_rows)
    return ids, arts


def load_with_script(config, revision):
    import datasets
    ds = datasets.load_dataset(REPO, config, revision=revision, trust_remote_code=True)
    out = {s: (ds[s]["id"] if "id" in ds[s].column_names else [None] * len(ds[s]), ds[s]["article"]) for s in SPLITS}
    src = {"source": "hub-script", "requested_revision": revision, "resolved_sha": None,
           "datasets_version": datasets.__version__}
    try:
        from huggingface_hub import HfApi
        src["resolved_sha"] = HfApi().dataset_info(REPO, revision=revision).sha
    except Exception as e:
        src["resolved_sha_error"] = str(e)
    return out, src


def norm_hash(text):
    return hashlib.sha1(" ".join((text or "").split()).lower().encode("utf-8")).hexdigest()



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="local model dir (Llama-2-7b-hf or opt-1.3b)")
    ap.add_argument("--tag", required=True, help="short tokenizer tag used in file names, e.g. llama2 / opt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="section", help="dataset config: section (default) or document")
    ap.add_argument("--revision", default="refs/convert/parquet",
                    help="Hub revision. With --source parquet use the parquet branch (resolved to a commit SHA)")
    ap.add_argument("--source", choices=["parquet", "script", "local"], default="local")
    ap.add_argument("--local_root", default=None, help="with --source local: directory holding <config>/**.parquet")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--seed", type=int, default=1234, help="document-selection seed (recorded)")
    ap.add_argument("--ft_steps", type=int, default=400)
    ap.add_argument("--ft_lengths", default="8192,4096")
    ap.add_argument("--bench_lengths", default="4096,8192")
    ap.add_argument("--bench_chunks", type=int, default=60, help="chunks per length (10 trials x 6 steps)")
    ap.add_argument("--calib_chunks", type=int, default=64)
    ap.add_argument("--calib_lengths", default="8192,4096")
    ap.add_argument("--test_tokens", type=int, default=2_000_000)
    ap.add_argument("--test_full", action="store_true", help="also write the complete test split stream")
    ap.add_argument("--stats_max_docs", type=int, default=None, help="limit docs per split for statistics (debug)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
    if tok.bos_token_id is None or tok.eos_token_id is None:
        raise RuntimeError("tokenizer needs BOS and EOS ids")
    out = os.path.join(a.out, a.tag)
    if os.path.exists(os.path.join(out, "pubmed_split_stats.json")):
        raise FileExistsError(f"{out} already prepared; choose a new --out (artefacts are never overwritten)")
    os.makedirs(out, exist_ok=True)


    if a.source == "parquet":
        paths, src = load_parquet_branch(a.config, a.revision, a.cache_dir)
        splits = {s: read_split(paths[s]) for s in SPLITS}
    elif a.source == "local":
        paths, src = load_local_parquet(a.local_root, a.config)
        splits = {s: read_split(paths[s]) for s in SPLITS}
    else:
        splits, src = load_with_script(a.config, a.revision)
    for s in SPLITS:
        if not splits[s][1]:
            raise RuntimeError(f"split {s} is empty")
    common = {"dataset": REPO, "dataset_config": a.config, "dataset_revision": src.get("resolved_sha"),
              "dataset_source": src, "field": "article (abstract ignored)", "tokenizer_tag": a.tag,
              "tokenizer": tokenizer_identity(tok), "selection_seed": a.seed,
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "script": "scripts/prep_pubmed.py",
              "script_sha256": sha256_file(os.path.abspath(__file__)),
              "boundary_handling": "[BOS] d1 [EOS] d2 [EOS] ... ; each doc tokenised with add_special_tokens=False "
                                   "(equivalent to the authors' tokenizer(eos.join(texts)))",
              "packing": "consecutive fixed-length chunks of the stream, no padding, incomplete tail dropped"}


    hashes = {s: [norm_hash(t) for t in splits[s][1]] for s in SPLITS}
    sets = {s: set(h) for s, h in hashes.items()}
    overlap = {"train&validation": len(sets["train"] & sets["validation"]),
               "train&test": len(sets["train"] & sets["test"]),
               "validation&test": len(sets["validation"] & sets["test"]),
               "empty_articles": {s: int(sum(1 for t in splits[s][1] if not (t or "").strip())) for s in SPLITS}}
    print("[prep] cross-split duplicate articles (normalised text):", overlap, flush=True)
    banned_for_train = sets["test"] | sets["validation"]
    banned_for_val = sets["test"]


    stats = {"common": common, "cross_split_overlap": overlap, "splits": {}}
    tokenized = {}
    for s in SPLITS:
        texts = splits[s][1][: a.stats_max_docs] if a.stats_max_docs else splits[s][1]
        print(f"[prep] tokenizing {s}: {len(texts)} docs", flush=True)
        toks = tokenize_docs(tok, texts)
        tokenized[s] = toks
        st = length_stats([len(t) for t in toks])
        st["n_docs_in_split"] = len(splits[s][1])
        st["n_docs_tokenized_for_stats"] = len(texts)
        stats["splits"][s] = st
    with open(os.path.join(out, "pubmed_split_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    rng = np.random.default_rng(a.seed)
    order = {s: rng.permutation(len(tokenized[s])) for s in SPLITS}

    def eligible(s, banned):
        return [int(i) for i in order[s] if len(tokenized[s][i]) > 0 and hashes[s][i] not in banned]

    report = {}


    tr = eligible("train", banned_for_train)
    ft_lengths = [int(x) for x in a.ft_lengths.split(",") if x]
    need_ft = a.ft_steps * max(ft_lengths) + 2
    stream, docs = build_stream([tokenized["train"][i] for i in tr], tr, tok.bos_token_id, tok.eos_token_id,
                                max_tokens=need_ft)
    used_ft_docs = set(docs[:, 0].tolist())
    for L in ft_lengths:
        starts = chunk_starts(len(stream), L, a.ft_steps)
        comp = chunk_composition(docs, starts, L)
        meta = dict(common, split="train", purpose="fine-tuning", chunk_len=L, n_chunks=int(len(starts)),
                    note=f"first {a.ft_steps} chunks of the seeded document stream; every method and every seed uses "
                         "exactly these chunks (the seed only permutes their order)", composition=comp)
        save_artifact(out, f"pubmed_train_ft_L{L}", stream, docs, meta, starts)
        report[f"train_ft_L{L}"] = comp
    rest = [i for i in tr if i not in used_ft_docs]
    bench_lengths = [int(x) for x in a.bench_lengths.split(",") if x]
    need_b = a.bench_chunks * max(bench_lengths) + 2
    bstream, bdocs = build_stream([tokenized["train"][i] for i in rest], rest, tok.bos_token_id, tok.eos_token_id,
                                  max_tokens=need_b)
    assert not (set(bdocs[:, 0].tolist()) & used_ft_docs)
    for L in bench_lengths:
        starts = chunk_starts(len(bstream), L, a.bench_chunks)
        comp = chunk_composition(bdocs, starts, L)
        meta = dict(common, split="train", purpose="memory-timing-benchmark", chunk_len=L, n_chunks=int(len(starts)),
                    note="documents disjoint from the fine-tuning subset; trial t uses chunks "
                         "[t*steps_per_trial, (t+1)*steps_per_trial) for EVERY method", composition=comp)
        save_artifact(out, f"pubmed_train_bench_L{L}", bstream, bdocs, meta, starts)
        report[f"train_bench_L{L}"] = comp


    va = eligible("validation", banned_for_val)
    calib_lengths = [int(x) for x in a.calib_lengths.split(",") if x]
    vstream, vdocs = build_stream([tokenized["validation"][i] for i in va], va, tok.bos_token_id, tok.eos_token_id,
                                  max_tokens=a.calib_chunks * max(calib_lengths) + 2)
    for L in calib_lengths:
        starts = chunk_starts(len(vstream), L, a.calib_chunks)
        comp = chunk_composition(vdocs, starts, L)
        meta = dict(common, split="validation", purpose="retention-calibration", chunk_len=L,
                    n_chunks=int(len(starts)), composition=comp)
        save_artifact(out, f"pubmed_val_calib_L{L}", vstream, vdocs, meta, starts)
        report[f"val_calib_L{L}"] = comp


    te = [i for i in order["test"] if len(tokenized["test"][i]) > 0]
    tstream, tdocs = build_stream([tokenized["test"][i] for i in te], te, tok.bos_token_id, tok.eos_token_id,
                                  max_tokens=a.test_tokens)
    if len(tstream) < a.test_tokens:
        raise RuntimeError(f"test split has only {len(tstream)} tokens")
    tstream = tstream[: a.test_tokens]
    tdocs = tdocs[tdocs[:, 1] < a.test_tokens]
    tdocs[:, 2] = np.minimum(tdocs[:, 2], a.test_tokens)
    comp8 = chunk_composition(tdocs, chunk_starts(len(tstream), 8192), 8192)
    meta = dict(common, split="test", purpose="perplexity", chunk_len=None,
                note=f"exactly {a.test_tokens} tokens of the seeded test-document stream (last doc truncated)",
                composition_at_8192=comp8)
    save_artifact(out, "pubmed_test_ppl_2M", tstream, tdocs, meta)
    report["test_ppl_2M_at_8192"] = comp8
    if a.test_full:
        fstream, fdocs = build_stream([tokenized["test"][i] for i in te], te, tok.bos_token_id, tok.eos_token_id)
        save_artifact(out, "pubmed_test_full", fstream, fdocs, dict(common, split="test", purpose="perplexity-full"))


    with open(os.path.join(out, "prep_composition.json"), "w") as f:
        json.dump(report, f, indent=2)
    lines = [f"# PubMed preparation report ({a.tag})", "", f"- dataset: `{REPO}` config `{a.config}`, "
             f"revision `{src.get('resolved_sha')}` (source: {src['source']})",
             f"- tokenizer: `{common['tokenizer']['name_or_path']}` ({common['tokenizer']['class']}, "
             f"transformers {common['tokenizer']['transformers']})", f"- selection seed: {a.seed}",
             f"- cross-split duplicates: {overlap}", "", "## Splits (all documents)", "",
             "| split | docs | tokens | mean | median | p90 | max | >4096 | >8192 | tokens in docs >8192 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SPLITS:
        x = stats["splits"][s]
        lines.append(f"| {s} | {x['n_docs']} | {x['n_tokens']} | {x['mean']:.0f} | {x['percentiles']['p50']:.0f} | "
                     f"{x['percentiles']['p90']:.0f} | {x['max']} | {x['frac_docs_gt_4096']:.1%} | "
                     f"{x['frac_docs_gt_8192']:.1%} | {x['frac_tokens_in_docs_gt_8192']:.1%} |")
    lines += ["", "## Long-context composition of the packed inputs", "",
              "| subset | chunks | docs/chunk (mean) | largest single-doc share (mean) | chunks inside one doc |",
              "|---|---|---|---|---|"]
    for k, c in report.items():
        if not c["n_chunks"]:
            lines.append(f"| {k} | 0 | - | - | - |")
            continue
        lines.append(f"| {k} | {c['n_chunks']} | {c['docs_per_chunk_mean']:.2f} | "
                     f"{c['largest_single_doc_share_mean']:.2f} | {c['chunks_entirely_inside_one_document_frac']:.1%} |")
    with open(os.path.join(out, "PREP_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[prep] done -> {out}")


if __name__ == "__main__":
    main()
