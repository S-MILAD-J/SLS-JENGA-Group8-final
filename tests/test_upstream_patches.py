import os
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT, SRC, needs_jenga

PATCHES = os.path.join(ROOT, "upstream", "patches")


def _apply(src_root, patch, check_only=False, reverse=False):
    cmd = ["git", "apply", "-p1"] + (["--check"] if check_only else []) + (["-R"] if reverse else []) + [patch]
    return subprocess.run(cmd, cwd=src_root, capture_output=True, text=True)


@needs_jenga
def test_core_patch_is_applied():
    up = os.path.dirname(SRC)
    r = _apply(up, os.path.join(PATCHES, "core", "0001-selection-policy-hook.patch"), check_only=True, reverse=True)
    assert r.returncode == 0, r.stderr


@needs_jenga
@pytest.mark.skipif(os.environ.get("JREPRO_SKIP_SLOW") == "1", reason="slow")
def test_predictor_findings_original_and_corrected(tmp_path):
    up = os.path.dirname(SRC)
    opt = tmp_path / "opt"
    shutil.copytree(os.path.join(up, "src"), opt / "src")
    for p in sorted(os.listdir(os.path.join(PATCHES, "optional-predictor-training"))):
        r = _apply(str(opt), os.path.join(PATCHES, "optional-predictor-training", p))
        assert r.returncode == 0, r.stderr
    script = os.path.join(ROOT, "predictor_ablation", "verify_predictor_training_issues.py")
    env = {k: v for k, v in os.environ.items() if not k.startswith("JENGA_PRED")}
    for src, expect in ((SRC, "original"), (str(opt / "src"), "corrected")):
        e = dict(env, PYTHONPATH=src)
        r = subprocess.run([sys.executable, script, "--expect", expect], capture_output=True, text=True, env=e)
        assert r.returncode == 0, (expect, r.stdout[-4000:], r.stderr[-2000:])
        assert "23/23 checks passed" in r.stdout


@needs_jenga
def test_main_experiments_refuse_predictor_fix_flags(monkeypatch):
    from jrepro.upstream import UpstreamError, verify_upstream
    monkeypatch.setenv("JENGA_AE_DIR", os.path.dirname(SRC))
    verify_upstream()
    monkeypatch.setenv("JENGA_PRED_FIX", "1")
    with pytest.raises(UpstreamError):
        verify_upstream()
    monkeypatch.delenv("JENGA_PRED_FIX")
    monkeypatch.setenv("JENGA_MODE", "adaptive")
    with pytest.raises(UpstreamError):
        verify_upstream()
