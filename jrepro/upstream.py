import os
import subprocess
import sys

from .hashing import sha256_file, sha256_tree

UPSTREAM_URL = "https://github.com/Pairshoe/Jenga-AE"
UPSTREAM_COMMIT = "23764a675c8a85ab5af546f4f0ea7c241550b335"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
PATCH_DIR = os.path.join(REPO_ROOT, "upstream", "patches")

PRED_FIX_VARS = ("JENGA_PRED_FIX", "JENGA_PRED_FIX_OPTIM", "JENGA_PRED_FIX_FP32")
LEGACY_VARS = ("JENGA_MODE", "JENGA_SPARSE", "JENGA_PRED", "JENGA_PRUNE_INTERVAL", "JENGA_HEADW_LR")


class UpstreamError(RuntimeError):
    pass


def upstream_dir():
    d = os.environ.get("JENGA_AE_DIR")
    if not d:
        raise UpstreamError("JENGA_AE_DIR is not set (see configs/cluster.env.example)")
    d = os.path.abspath(os.path.expanduser(d))
    if not os.path.isdir(os.path.join(d, "src", "jenga")):
        raise UpstreamError(f"JENGA_AE_DIR={d} does not contain src/jenga")
    return d


def ensure_importable():
    d = upstream_dir()
    src = os.path.join(d, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return d


def _git(d, *args):
    try:
        return subprocess.check_output(["git", "-C", d, *args], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None




CORE_PATCHED_FILES = {
    "src/jenga/models/modeling_llama.py": "08f10419d4aaf88ee0efa91cc62fa363198b6566c4adf88103465338ec361ba7",
    "src/jenga/selection_hook.py": "a996ced5155aa098dcf533460c6baf3c2cedbf897d694e890229c81dfee437c8",
}
OPTIONAL_PATCHED_FILES = {
    "src/jenga/trainer/predictor_trainer.py": "f5f0e6cbb4b9caff7b724e3eea22887892389fe21be80b10b6454d057bbba5b3",
    "src/jenga/models/predictor.py": "e873e11aabc1477172038de6b3b8bb828a24ad4d509d1effd4a4851a5b7b78d8",
    "src/jenga/ops/flash_block.py": "3702ac45555754be817128ab753c57a73b0f7199f4239a55c230fa257d434070",
}
CHECKED_PATHS = ("src", "scripts", "setup.py")
_HARMLESS = ("__pycache__/", ".pyc", ".egg-info")


def _status_entries(d):
    """[(code, path)] of modified / untracked / ignored files below CHECKED_PATHS (None if git fails)."""
    try:
        out = subprocess.check_output(["git", "-C", d, "status", "--porcelain=v1", "--untracked-files=all",
                                       "--ignored", "--", *CHECKED_PATHS], stderr=subprocess.DEVNULL, text=True)
    except Exception:
        return None
    ent = []
    for line in out.splitlines():
        if not line.strip():
            continue
        code, path = line[:2], line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ")[1]
        if any(h in path for h in _HARMLESS):
            continue
        ent.append((code, path))
    return ent


def verify_upstream(require_core_patch=True, forbid_pred_fix=True, allow_optional_patch=False):
    d = upstream_dir()
    info = {"url": UPSTREAM_URL, "dir": d, "expected_commit": UPSTREAM_COMMIT}
    head = _git(d, "rev-parse", "HEAD")
    info["commit"] = head
    info["commit_matches"] = head == UPSTREAM_COMMIT if head else False
    if not head:
        raise UpstreamError(f"{d} is not a git checkout (or git is unavailable). Create it with "
                            "setup/02_prepare_upstream.sh so the exact commit can be verified.")
    if head != UPSTREAM_COMMIT:
        raise UpstreamError(f"{d} is at commit {head}, expected {UPSTREAM_COMMIT}. "
                            "Use setup/02_prepare_upstream.sh (fresh directory).")
    entries = _status_entries(d)
    if entries is None:
        raise UpstreamError(f"git status failed in {d}")
    allowed = dict(CORE_PATCHED_FILES)
    if allow_optional_patch:
        allowed.update(OPTIONAL_PATCHED_FILES)
    unexpected, wrong_hash, changed = [], [], {}
    for code, path in entries:
        if path not in allowed:
            unexpected.append(f"{code} {path}")
            continue
        h = sha256_file(os.path.join(d, path))
        changed[path] = h
        if h != allowed[path]:
            wrong_hash.append(path)
    info["modified_files"] = changed
    if unexpected:
        raise UpstreamError(f"unexpected modifications in {d}: {unexpected}. Only the core patch"
                            + (" and the optional predictor patch are" if allow_optional_patch else " is")
                            + " permitted; use a clean checkout (setup/02_prepare_upstream.sh).")
    if wrong_hash:
        raise UpstreamError(f"patched files differ from the permitted patch content: {wrong_hash}")
    core_files = set(CORE_PATCHED_FILES)
    core_present = core_files & set(changed)
    if core_present and core_present != core_files:
        raise UpstreamError(f"core patch only partially applied: {sorted(core_present)}")
    info["core_patch_applied"] = core_present == core_files
    info["optional_predictor_fix_patch_applied"] = bool(set(OPTIONAL_PATCHED_FILES) & set(changed))
    info["legacy_novelty_code_present"] = False
    src_hash, n = sha256_tree(os.path.join(d, "src", "jenga"), suffixes=(".py",))
    info["jenga_src_sha256"], info["jenga_src_files"] = src_hash, n
    if info["core_patch_applied"]:
        info["selection_hook_sha256"] = changed["src/jenga/selection_hook.py"]
    info["patch_files"] = {}
    for sub in ("core", "optional-predictor-training"):
        p = os.path.join(PATCH_DIR, sub)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                info["patch_files"][f"{sub}/{f}"] = sha256_file(os.path.join(p, f))
    if require_core_patch and not info["core_patch_applied"]:
        raise UpstreamError("core patch upstream/patches/core/0001-selection-policy-hook.patch is not applied "
                            "(run setup/02_prepare_upstream.sh)")
    if forbid_pred_fix:
        if info["optional_predictor_fix_patch_applied"]:
            raise UpstreamError("the optional predictor-training patch is applied; main experiments need the "
                                "clean checkout")
        on = [v for v in PRED_FIX_VARS if os.environ.get(v, "0") not in ("", "0")]
        if on:
            raise UpstreamError(f"predictor-training corrections {on} must be OFF for reproduction experiments")
    legacy = [v for v in LEGACY_VARS if os.environ.get(v)]
    if legacy:
        raise UpstreamError(f"legacy environment variables {legacy} are set; they belong to the previous bundle. "
                            "Unset them (selection policies are passed explicitly here).")
    return info
