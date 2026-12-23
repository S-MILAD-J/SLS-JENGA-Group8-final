import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FLOAT = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def parse_memory(text):
    rows = []
    for line in text.splitlines():
        m = re.search(r"(before|after) (forward|backward|step) allocaiton: " + FLOAT + r", peak memory: " + FLOAT +
                      r", reserve: " + FLOAT, line)
        if m:
            rows.append({"when": m.group(1), "phase": m.group(2), "alloc_MiB": float(m.group(3)),
                         "peak_MiB": float(m.group(4)), "reserved_MiB": float(m.group(5))})
    after_fwd = [r["alloc_MiB"] for r in rows if r["when"] == "after" and r["phase"] == "forward"]
    reserves = [r["reserved_MiB"] for r in rows]
    peaks = [r["peak_MiB"] for r in rows]
    return rows, {
        "authors_plot_metric_last_reserved_GiB": reserves[-1] / 1024 if reserves else None,
        "authors_oom_rule_lt10_reserve_lines": len(reserves) < 10,
        "after_forward_alloc_GiB_per_step": [x / 1024 for x in after_fwd],
        "after_forward_alloc_GiB_last_step": after_fwd[-1] / 1024 if after_fwd else None,
        "max_peak_alloc_GiB_any_phase": max(peaks) / 1024 if peaks else None,
        "n_steps_logged": len(after_fwd),
    }


def parse_time(text):
    rows = []
    for line in text.splitlines():
        m = re.search(r"forward time: " + FLOAT + r", backward time: " + FLOAT + r", optimizer step time: " + FLOAT +
                      r", total time: " + FLOAT, line)
        if m:
            rows.append({"forward_ms": float(m.group(1)), "backward_ms": float(m.group(2)),
                         "optimizer_ms": float(m.group(3)), "total_ms": float(m.group(4))})
    return rows, {
        "authors_plot_metric_last_total_ms": rows[-1]["total_ms"] if rows else None,
        "total_ms_per_step": [r["total_ms"] for r in rows],
        "mean_total_ms_steps_2_to_4": (sum(r["total_ms"] for r in rows[1:]) / len(rows[1:])) if len(rows) > 1 else None,
        "n_steps_logged": len(rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s2_upstream_verbatim")
    ap.add_argument("--purpose", choices=["memory", "time"], required=True)
    ap.add_argument("--family", choices=["llama", "opt"], required=True)
    ap.add_argument("--model", required=True, help="checkpoint folder name inside CKPT_DIR: llama2 / opt-1.3b")
    ap.add_argument("--method", choices=["base", "llora", "jenga"], required=True, help="authors' names")
    ap.add_argument("--seq_len", type=int, required=True)
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--device_tag", default="l40")
    a = ap.parse_args()

    from jrepro.upstream import upstream_dir, verify_upstream
    from jrepro.runlog import Run
    up = upstream_dir()
    ckpt = os.environ.get("CKPT_DIR") or os.path.join(up, "checkpoints")
    dset = os.environ.get("AUTHORS_DATASET_DIR") or os.path.join(up, "dataset")
    cfg = vars(a).copy()
    cfg.update(ckpt_dir=ckpt, dataset_dir=dset, mode="verbatim authors' script",
               method_paper_name={"base": "LoRA", "llora": "LongLoRA", "jenga": "Jenga"}[a.method])
    with Run(stage=a.stage, name=f"{a.purpose}-{a.model}-{a.seq_len}-{a.method}-t{a.trial:02d}", config=cfg) as run:
        run.update_manifest(upstream=verify_upstream(require_core_patch=False))
        box = run.path("sandbox")
        os.makedirs(box)
        for name, target in (("src", os.path.join(up, "src")), ("scripts", os.path.join(up, "scripts")),
                             ("checkpoints", ckpt), ("dataset", dset)):
            os.symlink(os.path.abspath(target), os.path.join(box, name))
        os.makedirs(os.path.join(box, "logs"))
        os.makedirs(os.path.join(box, "output"))
        script = f"scripts/end2end-{a.purpose}/{a.family}-{a.method}.sh"
        args = [a.model, str(a.seq_len)] + (["False"] if a.purpose == "time" else []) + [a.device_tag]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(up, "src") + os.pathsep + env.get("PYTHONPATH", "")
        print(f"[verbatim] (cd {box} && bash {script} {' '.join(args)})", flush=True)
        p = subprocess.run(["bash", script, *args], cwd=box, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        print(p.stdout[-20000:])
        logdir = os.path.join(box, "logs", "end2end", a.purpose)
        logs = sorted(os.listdir(logdir)) if os.path.isdir(logdir) else []
        if len(logs) != 1:
            raise RuntimeError(f"expected one authors' log in {logdir}, found {logs}")
        text = open(os.path.join(logdir, logs[0])).read()
        os.replace(os.path.join(logdir, logs[0]), run.path("authors_" + logs[0]))
        rows, summ = (parse_memory if a.purpose == "memory" else parse_time)(text)
        run.write_json("parsed_steps.json", rows)
        low = (p.stdout + text).lower()
        oom = "out of memory" in low or "cublas_status_alloc_failed" in low
        if oom:
            raise RuntimeError("CUDA out of memory (authors' script)")

        if p.returncode != 0:
            raise RuntimeError(f"authors' script exited with {p.returncode}")
        if summ["n_steps_logged"] < 4:
            raise RuntimeError(f"only {summ['n_steps_logged']} steps logged")
        run.finish({"purpose": a.purpose, "model": a.model, "method": a.method, "seq_len": a.seq_len,
                    "trial": a.trial, **summ})


if __name__ == "__main__":
    from jrepro.runlog import run_main
    run_main(main)
