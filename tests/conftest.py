import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _upstream_src():
    d = os.environ.get("JENGA_AE_DIR")
    if d and os.path.isdir(os.path.join(d, "src", "jenga")):
        return os.path.join(d, "src")
    return None


SRC = _upstream_src()
if SRC and SRC not in sys.path:
    sys.path.insert(0, SRC)

needs_jenga = pytest.mark.skipif(SRC is None, reason="JENGA_AE_DIR (patched authors' checkout) not set")


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    r = tmp_path / "runs"
    monkeypatch.setenv("RUNS_ROOT", str(r))
    return r
