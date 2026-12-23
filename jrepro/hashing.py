import hashlib
import os

CHUNK = 1 << 22


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_tree(root, suffixes=(".py", ".sh", ".sbatch", ".patch", ".json", ".md", ".txt", ".env.example"),
                exclude_dirs=(".git", "__pycache__", "runs", "data", "results", ".pytest_cache")):
    h = hashlib.sha256()
    files = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in exclude_dirs)
        for f in fn:
            if f.endswith(suffixes):
                files.append(os.path.join(dp, f))
    for p in sorted(files):
        rel = os.path.relpath(p, root).replace(os.sep, "/")
        h.update(rel.encode() + b"\0")
        h.update(sha256_file(p).encode() + b"\n")
    return h.hexdigest(), len(files)


def sha256_tensor(t):
    import torch
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(raw)
    return h.hexdigest()


def sha256_state(named_tensors):
    h = hashlib.sha256()
    for k in sorted(named_tensors):
        h.update(k.encode() + b"=" + sha256_tensor(named_tensors[k]).encode() + b"\n")
    return h.hexdigest()
