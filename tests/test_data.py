import json
import os
import subprocess
import sys

import numpy as np
import pytest

from jrepro.data import TokenArtifact, build_stream, chunk_composition, chunk_starts, save_artifact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_stream_and_composition():
    docs = [np.arange(1, 11, dtype=np.uint16), np.arange(20, 25, dtype=np.uint16), np.arange(30, 60, dtype=np.uint16)]
    s, d = build_stream(docs, [7, 8, 9], bos_id=0, eos_id=2)
    assert s[0] == 0 and s[11] == 2 and len(s) == 1 + 11 + 6 + 31
    assert d[0].tolist() == [7, 1, 11] and d[1].tolist() == [8, 12, 17]
    st = chunk_starts(len(s), 8)
    assert st.tolist() == [0, 8, 16, 24, 32, 40]
    c = chunk_composition(d, st, 8)
    assert c["n_chunks"] == 6
    assert c["chunks_entirely_inside_one_document"] == 3


def test_artifact_roundtrip_and_no_overwrite(tmp_path):
    s, d = build_stream([np.arange(3, 100, dtype=np.uint16)], [0], 1, 2)
    st = chunk_starts(len(s), 16)
    save_artifact(str(tmp_path), "x", s, d, {"chunk_len": 16, "split": "train"}, st)
    a = TokenArtifact(str(tmp_path / "x.json"))
    assert a.chunk(1).tolist() == s[16:32].tolist()
    with pytest.raises(FileExistsError):
        save_artifact(str(tmp_path), "x", s, d, {"chunk_len": 16}, st)
    raw = tmp_path / "x.tokens.bin"
    b = bytearray(raw.read_bytes())
    b[5] ^= 1
    raw.write_bytes(bytes(b))
    with pytest.raises(RuntimeError, match="checksum"):
        TokenArtifact(str(tmp_path / "x.json"))


def _toy_tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(500):
        vocab[f"w{i}"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    t = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    t.save_pretrained(path)


def _toy_pubmed(root, rng):
    import pyarrow as pa
    import pyarrow.parquet as pq
    sizes = {"train": 300, "validation": 60, "test": 60}
    for split, n in sizes.items():
        arts = [" ".join(f"w{int(x)}" for x in rng.integers(0, 500, int(rng.integers(50, 900))))
                for _ in range(n)]
        if split == "test":
            arts[0] = "w1 w2 w3 duplicated article"
        if split == "train":
            arts[5] = "w1 w2 w3 duplicated article"
            arts[6] = ""
        os.makedirs(os.path.join(root, "section", split), exist_ok=True)
        pq.write_table(pa.table({"article": arts, "abstract": ["abs"] * n, "id": [f"{split}{i}" for i in range(n)]}),
                       os.path.join(root, "section", split, "0000.parquet"))


def _run_prep(tmp_path, out):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "prep_pubmed.py"), "--source", "local",
           "--local_root", str(tmp_path / "raw"), "--tokenizer", str(tmp_path / "tok"), "--tag", "toy",
           "--out", str(out), "--ft_steps", "6", "--ft_lengths", "512,256", "--bench_lengths", "256,512",
           "--bench_chunks", "4", "--calib_chunks", "3", "--calib_lengths", "512,256", "--test_tokens", "5000"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_prep_pubmed_end_to_end_and_deterministic(tmp_path):
    rng = np.random.default_rng(0)
    _toy_tokenizer(str(tmp_path / "tok"))
    _toy_pubmed(str(tmp_path / "raw"), rng)
    _run_prep(tmp_path, tmp_path / "out1")
    _run_prep(tmp_path, tmp_path / "out2")
    d1, d2 = tmp_path / "out1" / "toy", tmp_path / "out2" / "toy"
    names = sorted(f for f in os.listdir(d1) if f.endswith(".json") and f.startswith("pubmed_") and "stats" not in f)
    assert "pubmed_train_ft_L512.json" in names and "pubmed_test_ppl_2M.json" in names
    for n in names:
        m1, m2 = json.load(open(d1 / n)), json.load(open(d2 / n))
        assert m1["files"]["tokens.bin"]["sha256"] == m2["files"]["tokens.bin"]["sha256"], n
    stats = json.load(open(d1 / "pubmed_split_stats.json"))
    assert stats["cross_split_overlap"]["train&test"] == 1
    assert stats["cross_split_overlap"]["empty_articles"]["train"] == 1
    ft = TokenArtifact(str(d1 / "pubmed_train_ft_L512.json"))
    be = TokenArtifact(str(d1 / "pubmed_train_bench_L512.json"))
    assert not set(ft.docs[:, 0].tolist()) & set(be.docs[:, 0].tolist())

    assert 5 not in ft.docs[:, 0].tolist() and 6 not in ft.docs[:, 0].tolist()
    te = TokenArtifact(str(d1 / "pubmed_test_ppl_2M.json"))
    assert len(te.stream) == 5000 and te.meta["split"] == "test"
    assert ft.n_chunks() == 6 and TokenArtifact(str(d1 / "pubmed_train_ft_L256.json")).n_chunks() == 6

    assert TokenArtifact(str(d1 / "pubmed_train_ft_L256.json")).chunk(0).tolist() == ft.chunk(0)[:256].tolist()
    assert ft.stream[0] == 1
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "validate_data.py"), str(d1)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
