import contextlib
import datetime as _dt
import io
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import traceback

from .hashing import sha256_tree
from .upstream import REPO_ROOT

SCHEMA_VERSION = 1


OOM_EXIT_CODE = 86
_OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed")


def is_oom_error(exc_type, exc):
    return "OutOfMemoryError" in getattr(exc_type, "__name__", "") or any(
        m in str(exc).lower() for m in _OOM_MARKERS)


def run_main(main):
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:          # noqa: BLE001
        traceback.print_exc()
        sys.exit(OOM_EXIT_CODE if is_oom_error(type(e), e) else 1)


def runs_root():
    r = os.environ.get("RUNS_ROOT")
    if not r:
        raise RuntimeError("RUNS_ROOT is not set (see configs/cluster.env.example)")
    return os.path.abspath(os.path.expanduser(r))


def utc_now():
    return _dt.datetime.now(_dt.timezone.utc)


def make_experiment_id(stage, name):
    ts = utc_now().strftime("%Y%m%dT%H%M%SZ")
    job = os.environ.get("SLURM_JOB_ID", "local")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task:
        job = f"{job}_{task}"
    safe = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in name)
    return f"{stage}__{safe}__{ts}__{job}__{secrets.token_hex(2)}"


def _cmd(args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=30).strip()
    except Exception:
        return None


def code_identity():
    info = {"repo_root": REPO_ROOT}
    commit = _cmd(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"])
    info["git_commit"] = commit
    if commit:
        dirty = _cmd(["git", "-C", REPO_ROOT, "status", "--porcelain"])
        info["git_dirty"] = bool(dirty)
    h, n = sha256_tree(REPO_ROOT)
    info["source_sha256"], info["source_files_hashed"] = h, n
    return info


def software_environment():
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "hostname": socket.gethostname()}
    for mod in ("torch", "transformers", "peft", "accelerate", "datasets", "tokenizers", "flash_attn", "numpy",
                "triton", "safetensors", "huggingface_hub"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:
            env[mod] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        env["torch_cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu_name"] = p.name
            env["gpu_total_memory_GiB"] = round(p.total_memory / 2**30, 2)
            env["gpu_count_visible"] = torch.cuda.device_count()
    except Exception:
        pass
    env["nvidia_smi"] = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,"
                                            "power.limit", "--format=csv,noheader"])
    env["slurm"] = {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in (
        "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION",
        "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_SUBMIT_DIR")}
    env["env_vars"] = {k: os.environ.get(k) for k in (
        "PYTORCH_CUDA_ALLOC_CONF", "CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
        "HF_HUB_OFFLINE", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS")}
    return env


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


class Run:

    def __init__(self, stage, name, config, root=None, extra_manifest=None):
        self.stage, self.name, self.config = stage, name, config
        self.root = root or runs_root()
        self.experiment_id = make_experiment_id(stage, name)
        self.dir = os.path.join(self.root, stage, self.experiment_id)
        self.extra_manifest = extra_manifest or {}
        self._metrics = None
        self._log = None


    def __enter__(self):
        os.makedirs(self.dir, exist_ok=False)
        self._log = open(os.path.join(self.dir, "raw.log"), "a", buffering=1)
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(self._stdout, self._log)
        sys.stderr = _Tee(self._stderr, self._log)
        self.started = utc_now()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "stage": self.stage,
            "name": self.name,
            "start_time_utc": self.started.isoformat(),
            "command": sys.argv,
            "cwd": os.getcwd(),
            "code": code_identity(),
            "software": software_environment(),
            "config": self.config,
        }
        manifest.update(self.extra_manifest)
        self.write_json("manifest.json", manifest)
        self._status("running")
        print(f"[run] experiment_id={self.experiment_id}\n[run] dir={self.dir}", flush=True)
        return self

    def update_manifest(self, **kv):
        p = os.path.join(self.dir, "manifest.json")
        with open(p) as f:
            m = json.load(f)
        m.update(kv)
        self.write_json("manifest.json", m)

    def write_json(self, fname, obj):
        p = os.path.join(self.dir, fname)
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2, default=str)
        os.replace(tmp, p)
        return p

    save_json = write_json

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def _status(self, status, **kv):
        d = {"experiment_id": self.experiment_id, "status": status, "updated_utc": utc_now().isoformat()}
        d.update(kv)
        self.write_json("status.json", d)

    def finish(self, metrics):
        self._metrics = metrics

    def __exit__(self, exc_type, exc, tb):
        end = utc_now()
        dur = (end - self.started).total_seconds()
        try:
            if exc_type is None:
                if self._metrics is None:
                    self._status("failed", error="run ended without calling finish()", duration_s=dur)
                else:
                    self.write_json("metrics.json", self._metrics)
                    self._status("completed", duration_s=dur)
            else:
                is_oom = is_oom_error(exc_type, exc)
                status = "oom" if is_oom else "failed"
                traceback.print_exception(exc_type, exc, tb)
                self._status(status, error=f"{exc_type.__name__}: {exc}"[:4000], duration_s=dur)
        finally:
            sys.stdout, sys.stderr = self._stdout, self._stderr
            self._log.close()
        return False


def read_run(run_dir):
    out = {"dir": run_dir}
    for f in ("manifest", "status", "metrics"):
        p = os.path.join(run_dir, f + ".json")
        if os.path.exists(p):
            with open(p) as fh:
                out[f] = json.load(fh)
    return out


@contextlib.contextmanager
def nullrun():
    yield None
