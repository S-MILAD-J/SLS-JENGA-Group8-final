import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_fake_cluster(tmp, module_fail=None, with_venv=True, extra=""):
    tmp = str(tmp)
    binp = os.path.join(tmp, "bin")
    os.makedirs(binp, exist_ok=True)
    modlog = os.path.join(tmp, "module.log")
    fail = f'[ "$2" = "{module_fail}" ] && {{ echo "Lmod has detected the following error: $2" >&2; exit 1; }}' \
        if module_fail else ""
    with open(os.path.join(binp, "module"), "w") as f:
        f.write(f'#!/bin/bash\necho "$*" >> "{modlog}"\n{fail}\nexit 0\n')
    os.chmod(os.path.join(binp, "module"), 0o755)
    venv = os.path.join(tmp, "venv")
    if with_venv:
        os.makedirs(os.path.join(venv, "bin"), exist_ok=True)
        real_bin = os.path.dirname(sys.executable)
        with open(os.path.join(venv, "bin", "activate"), "w") as f:
            f.write(f'export PATH="{real_bin}:$PATH"\nexport VIRTUAL_ENV="{venv}"\n')
        with open(os.path.join(venv, "pyvenv.cfg"), "w") as f:
            f.write("version = %d.%d.%d\n" % sys.version_info[:3])
    work = os.path.join(tmp, "work")
    env_file = os.path.join(tmp, "cluster.env")
    with open(env_file, "w") as f:
        f.write(f'''export WORK_ROOT="{work}"
export RUNS_ROOT="$WORK_ROOT/runs"
export DATA_ROOT="$WORK_ROOT/data"
export RESULTS_ROOT="$WORK_ROOT/results"
export LOG_ROOT="$WORK_ROOT/slurm_logs"
export JENGA_AE_DIR="{os.environ.get("JENGA_AE_DIR", "/nonexistent")}"
export CKPT_DIR="{tmp}/ckpt"
export AUTHORS_DATASET_DIR="{tmp}/dataset"
export LLAMA2_PATH="$CKPT_DIR/llama2"
export OPT13_PATH="$CKPT_DIR/opt-1.3b"
export PREDICTOR_DIR="$CKPT_DIR/predictor"
export RELEASED_ADAPTERS="$CKPT_DIR/peft_model/rp"
export PYTHON_MODULE="Python/3.11.3-GCCcore-12.3.0"
export CUDA_MODULE="CUDA/12.1.1"
export VENV_DIR="{venv}"
export SLURM_GPU_PARTITION="gpu"
export SLURM_CPU_PARTITION="compute"
export SLURM_GPU_GRES="gpu:1"
export SLURM_ACCOUNT=""
{extra}
''')



    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "JENGA_PRED", "RUNS_ROOT", "BASH_FUNC_", "LMOD", "MODULE"))
           and k not in ("BASH_ENV", "ENV", "MODULEPATH", "LOADEDMODULES", "_LMFILES_")}
    env.update(PATH=f"{binp}:{os.environ['PATH']}", JREPRO_ENV_FILE=env_file, SLURM_SUBMIT_DIR=ROOT)
    return {"env": env, "work": work, "modlog": modlog, "bin": binp, "env_file": env_file, "tmp": tmp}


def bash(script, env, args=(), cwd=ROOT, timeout=300):
    return subprocess.run(["bash", script, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def bash_c(code, env, cwd=ROOT, timeout=300):
    return subprocess.run(["bash", "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
