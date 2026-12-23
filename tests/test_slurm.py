import glob
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = sorted(glob.glob(os.path.join(ROOT, "slurm", "*.sbatch")) + glob.glob(os.path.join(ROOT, "slurm", "*.sh")))


def test_bash_syntax():
    assert JOBS
    for j in JOBS:
        r = subprocess.run(["bash", "-n", j], capture_output=True, text=True)
        assert r.returncode == 0, (j, r.stderr)


def test_jobs_have_no_site_specific_settings():
    for j in JOBS:
        s = open(j).read()
        assert not re.search(r"#SBATCH\s+--(partition|account|gres)", s), j
        assert "/home/" not in s and "/gpfs" not in s, j


def test_submit_all_is_dry_run_by_default(tmp_path):
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    (tmp_path / "sbatch").write_text("#!/bin/sh\necho SBATCH-CALLED >&2; exit 99\n")
    os.chmod(tmp_path / "sbatch", 0o755)
    for phase in ("data", "orig", "pubmed", "ft"):
        r = subprocess.run(["bash", os.path.join(ROOT, "slurm", "submit_all.sh"), phase], capture_output=True,
                           text=True, env=dict(env, MODE="full"))
        assert r.returncode == 0, r.stderr
        assert "SBATCH-CALLED" not in r.stderr
        assert "dry run: nothing submitted" in r.stdout
    r = subprocess.run(["bash", os.path.join(ROOT, "slurm", "submit_all.sh"), "ft"], capture_output=True, text=True,
                       env=dict(env, MODE="full"))
    lines = r.stdout.splitlines()
    assert sum("31_s5_finetune.sbatch" in x for x in lines) == 12
    assert sum("CONFIG=jenga-matched" in x and "afterok" in x for x in lines) == 3
    assert any("32_s5_ppl_finetuned" in x and "afterany" in x for x in lines)
    r = subprocess.run(["bash", os.path.join(ROOT, "slurm", "submit_all.sh"), "ft"], capture_output=True, text=True,
                       env=dict(env, MODE="full", MLP="dense"))
    lines = r.stdout.splitlines()
    assert r.returncode == 0, r.stderr
    assert sum(x.startswith("slurm/sub.sh 42_s5_finetune_densemlp.sbatch") for x in lines) == 12
    assert not any(x.startswith(("slurm/sub.sh 31_", "slurm/sub.sh 32_")) for x in lines)
    assert any("43_s5_ppl_finetuned_densemlp" in x and "afterany" in x for x in lines)
    r = subprocess.run(["bash", os.path.join(ROOT, "slurm", "submit_all.sh"), "ft"], capture_output=True, text=True,
                       env=dict(env, MODE="full", MLP="half"))
    assert r.returncode == 2


def test_every_stage_job_is_listed_in_the_manifest():
    import json
    m = json.load(open(os.path.join(ROOT, "configs", "experiments.json")))
    used = {e["job"] for e in m["experiments"]}
    for j in glob.glob(os.path.join(ROOT, "slurm", "[0-9]*.sbatch")):
        assert os.path.basename(j) in used, j
