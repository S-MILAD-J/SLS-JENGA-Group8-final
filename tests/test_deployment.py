import glob
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT, SRC, needs_jenga
from shell_env import bash, bash_c, make_fake_cluster

PY = sys.executable





def test_env_loads_cuda_module_and_creates_fresh_directories(tmp_path):
    fc = make_fake_cluster(tmp_path)
    assert not os.path.exists(fc["work"])
    r = bash_c('source setup/env.sh && echo "OK $RUNS_ROOT"', fc["env"])
    assert r.returncode == 0, r.stderr
    log = open(fc["modlog"]).read()
    assert "load Python/3.11.3-GCCcore-12.3.0" in log and "load CUDA/12.1.1" in log
    for d in ("runs", "data", "results", "slurm_logs"):
        assert os.path.isdir(os.path.join(fc["work"], d))
    assert os.path.isdir(os.path.join(ROOT, "selections"))


def test_fake_module_wins_over_site_lmod(tmp_path, monkeypatch):
    """Regression (Blythe, job 1642194): BASH_ENV=/usr/share/lmod/lmod/init/bash and exported
    BASH_FUNC_module%% re-define the real Lmod `module` in every non-interactive bash. The harness must
    remove them, or the fake module is never called."""
    site = tmp_path / "site_lmod.sh"
    site.write_text('module() { echo "REAL-LMOD $*" >&2; return 0; }\n')
    monkeypatch.setenv("BASH_ENV", str(site))
    monkeypatch.setenv("ENV", str(site))
    monkeypatch.setenv("BASH_FUNC_module%%", '() {  echo "REAL-LMOD $*" >&2; return 0\n}')
    fc = make_fake_cluster(tmp_path / "c")
    r = bash_c("source setup/env.sh && type -t module", fc["env"])
    assert r.returncode == 0, r.stderr
    assert "REAL-LMOD" not in r.stderr and r.stdout.strip().endswith("file")
    assert "load CUDA/12.1.1" in open(fc["modlog"]).read()


def test_env_fails_clearly_when_cuda_module_cannot_be_loaded(tmp_path):
    fc = make_fake_cluster(tmp_path, module_fail="CUDA/12.1.1")
    r = bash_c("source setup/env.sh && echo SHOULD-NOT-PRINT", fc["env"])
    assert r.returncode == 2 and "SHOULD-NOT-PRINT" not in r.stdout
    assert "module load CUDA/12.1.1 failed" in r.stderr


def test_env_fails_clearly_without_venv_or_with_placeholder(tmp_path):
    fc = make_fake_cluster(tmp_path, with_venv=False)
    r = bash_c("source setup/env.sh", fc["env"])
    assert r.returncode == 2 and "virtual environment" in r.stderr
    fc2 = make_fake_cluster(tmp_path / "b", extra='export WORK_ROOT="/path/to/your/project/share/jenga-sls"')
    r = bash_c("source setup/env.sh", fc2["env"])
    assert r.returncode == 2 and "placeholder" in r.stderr


def test_env_fails_on_python_version_mismatch(tmp_path):
    fc = make_fake_cluster(tmp_path)
    open(os.path.join(tmp_path, "venv", "pyvenv.cfg"), "w").write("version = 3.9.1\n")
    r = bash_c("source setup/env.sh", fc["env"])
    assert r.returncode == 2 and "built with Python 3.9" in r.stderr





def _common(tmp_path, body):
    fc = make_fake_cluster(tmp_path)
    return bash_c(f'source slurm/common.sh\n{body}', fc["env"])


def test_common_success_and_expected_oom(tmp_path):
    r = _common(tmp_path, "run_or_continue true\nOOM_OK=1 run_or_continue bash -c 'exit 86'\nfinish")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ok=1 expected-oom=1 failed=0" in r.stdout


def test_common_unexpected_oom_and_failure_fail_the_job(tmp_path):
    r = _common(tmp_path, "run_or_continue bash -c 'exit 86'\nfinish")
    assert r.returncode == 1 and "OOM-FAIL" in r.stdout
    r = _common(tmp_path / "b", "OOM_OK=1 run_or_continue bash -c 'exit 1'\nrun_or_continue true\nfinish")
    assert r.returncode == 1 and "FAILED" in r.stdout


def test_common_nothing_run_is_not_success(tmp_path):
    r = _common(tmp_path, "finish")
    assert r.returncode == 5


def test_common_record_failure(tmp_path):
    r = _common(tmp_path, "run_or_continue true\nrecord_failure 'selection empty'\nfinish")
    assert r.returncode == 1 and "selection empty" in r.stdout





@pytest.mark.parametrize("exc,code,status", [
    ("torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate')", 86, "oom"),
    ("RuntimeError('CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)')", 86, "oom"),
    ("ValueError('bad input')", 1, "failed"),
])
def test_run_main_exit_codes(tmp_path, exc, code, status):
    prog = f'''
import sys, torch
sys.path.insert(0, {ROOT!r})
from jrepro.runlog import Run, run_main
def main():
    with Run("s0_exit", "x", {{}}):
        raise {exc}
run_main(main)
'''
    env = dict(os.environ, RUNS_ROOT=str(tmp_path / "runs"))
    r = subprocess.run([PY, "-c", prog], env=env, capture_output=True, text=True)
    assert r.returncode == code, r.stderr[-2000:]
    (d,) = glob.glob(str(tmp_path / "runs" / "s0_exit" / "*"))
    assert json.load(open(os.path.join(d, "status.json")))["status"] == status





def _make_run(root, stage, name, job, status="completed", cfg=None):
    env = dict(os.environ, RUNS_ROOT=str(root))
    for k in [k for k in env if k.startswith("SLURM_")]:
        env.pop(k)
    if job != "local":
        env["SLURM_JOB_ID"] = job
    prog = f'''
import sys; sys.path.insert(0, {ROOT!r})
from jrepro.runlog import Run
with Run({stage!r}, {name!r}, {cfg or {}!r}) as r:
    if {status!r} == "completed":
        r.finish({{"x": 1}})
    elif {status!r} == "failed":
        raise ValueError("boom")
'''
    subprocess.run([PY, "-c", prog], env=env, capture_output=True, text=True)


def _list(root, *args):
    return subprocess.run([PY, os.path.join(ROOT, "scripts", "list_runs.py"), *args],
                          env=dict(os.environ, RUNS_ROOT=str(root)), capture_output=True, text=True)


def test_list_runs_matches_job_ids_exactly(tmp_path):
    root = tmp_path / "runs"
    _make_run(root, "s5_smoke", "jenga-adaptive-L8192-seed42", "123")
    _make_run(root, "s5_smoke", "jenga-adaptive-L8192-seed42", "1234")
    _make_run(root, "s5_smoke", "jenga-adaptive-L8192-seed42", "9123")
    _make_run(root, "s5_smoke", "jenga-adaptive-L8192-seed42", "123", status="failed")
    _make_run(root, "s5_smoke", "lora-L8192-seed42", "123")
    r = _list(root, "s5_smoke", "--completed", "--slurm_job", "123", "--name", "jenga-adaptive-L8192-seed42",
              "--expect_one")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.split()
    assert len(lines) == 1 and "__123__" in lines[0]
    m = json.load(open(os.path.join(root, lines[0], "manifest.json")))
    assert m["software"]["slurm"]["SLURM_JOB_ID"] == "123" and m["name"] == "jenga-adaptive-L8192-seed42"

    r = _list(root, "s5_smoke", "--completed", "--slurm_job", "12", "--expect_one")
    assert r.returncode == 3 and r.stdout == ""

    _make_run(root, "s5_smoke", "jenga-adaptive-L8192-seed42", "123")
    r = _list(root, "s5_smoke", "--completed", "--slurm_job", "123", "--name", "jenga-adaptive-L8192-seed42",
              "--expect_one")
    assert r.returncode == 3


def test_list_runs_missing_stage(tmp_path):
    r = _list(tmp_path / "runs", "s5_calibration", "--completed", "--slurm_job", "1", "--expect_one")
    assert r.returncode == 3


def test_slurm_jobs_never_pick_latest_directory():
    for f in glob.glob(os.path.join(ROOT, "slurm", "*")):
        s = open(f).read()
        assert "ls -dt" not in s and "ls -t" not in s, f
        assert not re.search(r"\|\s*head -1", s), f
    smoke = open(os.path.join(ROOT, "slurm", "01_smoke_gpu.sbatch")).read()
    assert re.search(r'list_runs\.py s5_smoke --completed --slurm_job "\$JOBTAG" --name jenga-adaptive-L8192-seed42 '
                     r'--expect_one', smoke)
    ft = open(os.path.join(ROOT, "slurm", "31_s5_finetune.sbatch")).read()
    assert "--slurm_job \"$CALIB_JOB\"" in ft and "--expect_one" in ft
    ppl = open(os.path.join(ROOT, "slurm", "32_s5_ppl_finetuned.sbatch")).read()
    assert '--slurm_job "$j" --expect_one' in ppl





def test_bench_job_fails_on_missing_input_and_on_failed_preflight(tmp_path):
    fc = make_fake_cluster(tmp_path)
    env = dict(fc["env"], DATASET="pubmed", PURPOSE="memory", FAMILY="llama", LEN="8192", TRIALS="2")
    r = bash("slurm/11_bench.sbatch", env)
    assert r.returncode == 2 and "not found" in r.stderr
    art = os.path.join(fc["work"], "data", "pubmed", "llama2")
    os.makedirs(art, exist_ok=True)
    open(os.path.join(art, "pubmed_train_bench_L8192.json"), "w").write("{}")
    r = bash("slurm/11_bench.sbatch", env)
    assert r.returncode == 4 and "preflight failed" in r.stderr


def test_ppl_job_fails_on_missing_or_empty_selection(tmp_path):
    fc = make_fake_cluster(tmp_path)
    r = bash("slurm/32_s5_ppl_finetuned.sbatch", dict(fc["env"], SELECT=str(tmp_path / "nope.txt")))
    assert r.returncode == 2 and "not found" in r.stderr
    sel = tmp_path / "empty.txt"
    sel.write_text("# only a comment\n\n")
    r = bash("slurm/32_s5_ppl_finetuned.sbatch", dict(fc["env"], SELECT=str(sel)))
    assert r.returncode == 1 and "is empty" in r.stdout + r.stderr
    r = bash("slurm/32_s5_ppl_finetuned.sbatch", dict(fc["env"], FT_JOBS="111:222"))
    assert r.returncode == 1 and "job 111 has no unique completed run" in r.stdout + r.stderr
    assert os.path.isfile(os.path.join(fc["work"], "results", "selections", "s5_ft_resolved_local.txt"))
    assert not glob.glob(os.path.join(ROOT, "selections", "*resolved*"))


def test_matched_finetune_fails_without_unique_calibration(tmp_path):
    fc = make_fake_cluster(tmp_path)
    r = bash("slurm/31_s5_finetune.sbatch", dict(fc["env"], CONFIG="jenga-matched", CALIB_JOB="4242"))
    assert r.returncode == 2 and "no unique completed calibration run" in r.stderr


def test_prep_job_fails_without_downloaded_pubmed(tmp_path):
    fc = make_fake_cluster(tmp_path)
    r = bash("slurm/00_prep_data_cpu.sbatch", fc["env"])
    assert r.returncode == 2 and "download_pubmed" in r.stderr





@needs_jenga
def test_cpu_checks_fail_when_pytest_or_checkpoints_fail(tmp_path):
    fc = make_fake_cluster(tmp_path)
    t = tmp_path / "t_fail.py"
    t.write_text("def test_x():\n    assert False\n")
    r = bash("setup/03_cpu_checks.sh", dict(fc["env"], JREPRO_PYTEST_TARGET=str(t)), timeout=600)
    assert r.returncode == 1, r.stdout[-3000:] + r.stderr[-2000:]
    (out,) = glob.glob(os.path.join(fc["work"], "results", "cpu_checks", "*"))
    summary = open(os.path.join(out, "SUMMARY.txt")).read()
    assert "FAIL  pytest" in summary and "FAIL  checkpoints" in summary and "PASS  upstream" in summary
    assert "assert False" in open(os.path.join(out, "pytest.log")).read()

    t.write_text("def test_x():\n    assert True\n")
    r = bash("setup/03_cpu_checks.sh", dict(fc["env"], JREPRO_PYTEST_TARGET=str(t)), timeout=600)
    assert r.returncode == 1
    assert "PASS  pytest" in r.stdout and "FAIL  checkpoints" in r.stdout


@needs_jenga
def test_checkpoint_report_into_fresh_directory(tmp_path):
    from test_checkpoints import _fake_release
    _fake_release(str(tmp_path / "pred"), layers=32)
    report = tmp_path / "fresh" / "runs" / "smoke_checkpoints" / "checkpoints_1.json"
    r = subprocess.run([PY, os.path.join(ROOT, "scripts", "verify_checkpoints.py"), "--predictor",
                        str(tmp_path / "pred"), "--report", str(report)], capture_output=True, text=True,
                       env=dict(os.environ, JREPRO_PIN_FILE=str(tmp_path / "nopin.json")))
    assert report.exists(), r.stdout + r.stderr
    assert json.load(open(report))["predictor"]["tensor_count"] == 12 * 32





@pytest.fixture(scope="module")
def pristine_clone(tmp_path_factory):
    if SRC is None:
        pytest.skip("JENGA_AE_DIR not set")
    from jrepro.upstream import UPSTREAM_COMMIT
    up = os.path.dirname(SRC)
    base = tmp_path_factory.mktemp("upstream") / "pristine"
    r = subprocess.run(["git", "clone", "-q", "--no-checkout", up, str(base)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["git", "-C", str(base), "checkout", "-q", "--detach", UPSTREAM_COMMIT],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return base


def _copy(pristine, tmp_path, patches=("core",)):
    d = tmp_path / "jenga"
    shutil.copytree(pristine, d, symlinks=True)
    for sub in patches:
        for p in sorted(glob.glob(os.path.join(ROOT, "upstream", "patches", sub, "*.patch"))):
            r = subprocess.run(["git", "apply", p], cwd=d, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
    return d


def _verify(monkeypatch, d, **kw):
    from jrepro.upstream import verify_upstream
    monkeypatch.setenv("JENGA_AE_DIR", str(d))
    for v in ("JENGA_PRED_FIX", "JENGA_PRED_FIX_OPTIM", "JENGA_PRED_FIX_FP32"):
        monkeypatch.delenv(v, raising=False)
    return verify_upstream(**kw)


def test_expected_patched_file_hashes_rederive(pristine_clone, tmp_path):
    from jrepro.hashing import sha256_file
    from jrepro.upstream import CORE_PATCHED_FILES, OPTIONAL_PATCHED_FILES
    d = _copy(pristine_clone, tmp_path, ("core", "optional-predictor-training"))
    for rel, h in {**CORE_PATCHED_FILES, **OPTIONAL_PATCHED_FILES}.items():
        assert sha256_file(os.path.join(d, rel)) == h, rel


def test_upstream_accepts_core_patch_and_pristine_for_verbatim(pristine_clone, tmp_path, monkeypatch):
    from jrepro.upstream import UpstreamError
    info = _verify(monkeypatch, _copy(pristine_clone, tmp_path / "a"))
    assert info["core_patch_applied"] and info["commit_matches"]
    pristine = _copy(pristine_clone, tmp_path / "b", patches=())
    assert not _verify(monkeypatch, pristine, require_core_patch=False)["core_patch_applied"]
    with pytest.raises(UpstreamError, match="not applied"):
        _verify(monkeypatch, pristine)


@pytest.mark.parametrize("tamper,match", [
    ("edit_other", "unexpected modifications"),
    ("edit_hook", "differ from the permitted patch"),
    ("new_file", "unexpected modifications"),
    ("ignored_file", "unexpected modifications"),
    ("script_edit", "unexpected modifications"),
    ("wrong_commit", "expected 23764a6"),
    ("no_git", "not a git checkout"),
])
def test_upstream_rejects_modifications(pristine_clone, tmp_path, monkeypatch, tamper, match):
    from jrepro.upstream import UpstreamError
    d = _copy(pristine_clone, tmp_path)
    if tamper == "edit_other":
        with open(d / "src/jenga/models/predictor.py", "a") as f:
            f.write("\n# local change\n")
    elif tamper == "edit_hook":
        with open(d / "src/jenga/selection_hook.py", "a") as f:
            f.write("\n# local change\n")
    elif tamper == "new_file":
        (d / "src/jenga/novelty.py").write_text("x = 1\n")
    elif tamper == "ignored_file":
        (d / "src/jenga/evil_tmp").write_text("x = 1\n")
    elif tamper == "script_edit":
        with open(d / "scripts/end2end-memory/llama-jenga.sh", "a") as f:
            f.write("\necho changed\n")
    elif tamper == "wrong_commit":
        subprocess.run(["git", "-C", str(d), "stash", "-u", "-q"], check=True)
        subprocess.run(["git", "-C", str(d), "checkout", "-q", "HEAD~1"], check=True)
    elif tamper == "no_git":
        shutil.rmtree(d / ".git")
    with pytest.raises(UpstreamError, match=match):
        _verify(monkeypatch, d)


def test_optional_patch_is_isolated(pristine_clone, tmp_path, monkeypatch):
    from jrepro.upstream import UpstreamError
    d = _copy(pristine_clone, tmp_path, ("core", "optional-predictor-training"))
    with pytest.raises(UpstreamError, match="unexpected modifications"):
        _verify(monkeypatch, d)
    with pytest.raises(UpstreamError, match="optional predictor-training patch is applied"):
        _verify(monkeypatch, d, allow_optional_patch=True)
    info = _verify(monkeypatch, d, allow_optional_patch=True, forbid_pred_fix=False)
    assert info["optional_predictor_fix_patch_applied"]





def _fake_sbatch(fc, reply="4711"):
    log = os.path.join(fc["tmp"], "sbatch.args")
    p = os.path.join(fc["bin"], "sbatch")
    with open(p, "w") as f:
        f.write(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{log}"\necho "{reply}"\n')
    os.chmod(p, 0o755)
    return log


def test_sub_sh_uses_configured_resources(tmp_path):
    fc = make_fake_cluster(tmp_path, extra='export SLURM_GPU_MEM="60G"\nexport SLURM_GPU_CPUS=10')
    log = _fake_sbatch(fc)
    r = bash("slurm/sub.sh", fc["env"], ["11_bench.sbatch", "DATASET=pubmed", "LEN=8192"])
    assert r.returncode == 0 and r.stdout.strip() == "4711", r.stderr
    args = open(log).read().split("\n")
    for a in ("--partition=gpu", "--gres=gpu:1", "--mem=60G", "--cpus-per-task=10",
              "--export=ALL,DATASET=pubmed,LEN=8192"):
        assert a in args, (a, args)
    assert os.path.isdir(os.path.join(fc["work"], "slurm_logs"))
    r = bash("slurm/sub.sh", fc["env"], ["00_prep_data_cpu.sbatch", "--", "--mem=80G"])
    args = open(log).read().split("\n")
    assert "--partition=compute" in args and not any(a.startswith("--gres") for a in args)
    assert args.index("--mem=80G") > args.index("--mem=64G")


def test_sub_sh_rejects_bad_input(tmp_path):
    fc = make_fake_cluster(tmp_path)
    _fake_sbatch(fc)
    assert bash("slurm/sub.sh", fc["env"], ["nope.sbatch"]).returncode == 2
    assert bash("slurm/sub.sh", fc["env"], ["11_bench.sbatch", "X=a,b"]).returncode == 2
    _fake_sbatch(fc, reply="sbatch: error: invalid partition")
    assert bash("slurm/sub.sh", fc["env"], ["11_bench.sbatch"]).returncode == 3


def test_no_job_hardcodes_memory_or_cpus():
    for f in glob.glob(os.path.join(ROOT, "slurm", "*.sbatch")):
        s = open(f).read()
        assert not re.search(r"#SBATCH\s+--(mem|cpus-per-task)", s), f





def _argparse_options(script):
    src = open(os.path.join(ROOT, "scripts", script)).read()
    return set(re.findall(r'add_argument\(\s*"(--[A-Za-z0-9_]+)"', src))


def _invocations(text):
    text = re.sub(r"\\\n\s*", " ", text)
    for line in text.splitlines():
        for m in re.finditer(r"scripts/([A-Za-z0-9_]+\.py)((?:\s+[^|;&<>]*)?)", line):
            yield m.group(1), re.findall(r"(?<![\w-])(--[A-Za-z0-9_]+)", m.group(2))


def test_documented_and_job_commands_use_existing_arguments():
    files = (glob.glob(os.path.join(ROOT, "slurm", "*")) + glob.glob(os.path.join(ROOT, "setup", "*.sh"))
             + glob.glob(os.path.join(ROOT, "*.md")) + glob.glob(os.path.join(ROOT, "docs", "*.md")))
    checked = 0
    for f in files:
        for script, flags in _invocations(open(f).read()):
            if not os.path.exists(os.path.join(ROOT, "scripts", script)):
                raise AssertionError(f"{f}: scripts/{script} does not exist")
            opts = _argparse_options(script)
            if script == "plan_bench.py":
                opts |= _argparse_options("bench_step.py")
            for fl in flags:
                if fl == "--":
                    continue
                assert fl in opts or fl == "--help", f"{os.path.relpath(f, ROOT)}: scripts/{script} has no {fl}"
                checked += 1
    assert checked > 100
