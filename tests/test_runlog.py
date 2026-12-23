import json
import os

import pytest

from jrepro.runlog import Run, read_run


def test_completed_run(runs_root):
    with Run("s0_test", "demo", {"a": 1}) as r:
        print("hello")
        r.finish({"x": 1.5})
    d = read_run(r.dir)
    assert d["status"]["status"] == "completed"
    assert d["metrics"] == {"x": 1.5}
    assert d["manifest"]["config"] == {"a": 1}
    assert "source_sha256" in d["manifest"]["code"]
    assert "hello" in open(os.path.join(r.dir, "raw.log")).read()


def test_failed_and_oom_runs_are_labelled_and_kept(runs_root):
    with pytest.raises(ValueError):
        with Run("s0_test", "bad", {}) as r1:
            raise ValueError("boom")
    assert read_run(r1.dir)["status"]["status"] == "failed"

    class OutOfMemoryError(RuntimeError):
        pass
    with pytest.raises(OutOfMemoryError):
        with Run("s0_test", "oom", {}) as r2:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate")
    st = read_run(r2.dir)["status"]
    assert st["status"] == "oom" and "metrics" not in read_run(r2.dir)


def test_missing_finish_is_failure(runs_root):
    with Run("s0_test", "nofinish", {}) as r:
        pass
    assert read_run(r.dir)["status"]["status"] == "failed"


def test_never_overwrites(runs_root, monkeypatch):
    import jrepro.runlog as rl
    monkeypatch.setattr(rl, "make_experiment_id", lambda stage, name: "fixed_id")
    with Run("s0_test", "a", {}) as r:
        r.finish({})
    with pytest.raises(FileExistsError):
        with Run("s0_test", "a", {}):
            pass
    assert json.load(open(os.path.join(r.dir, "status.json")))["status"] == "completed"
