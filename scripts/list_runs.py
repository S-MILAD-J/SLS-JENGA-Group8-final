import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.runlog import read_run, runs_root  # noqa: E402


def job_of_id(experiment_id):
    parts = experiment_id.split("__")
    return parts[-2] if len(parts) >= 5 else None


def job_of_manifest(manifest):
    sl = (manifest.get("software") or {}).get("slurm") or {}
    job = sl.get("SLURM_JOB_ID")
    if job and sl.get("SLURM_ARRAY_TASK_ID"):
        job = f"{job}_{sl['SLURM_ARRAY_TASK_ID']}"
    return job or "local"


def select(stage, completed=False, grep=None, slurm_job=None, name=None, status=None):
    d = os.path.join(runs_root(), stage)
    if not os.path.isdir(d):
        return None
    out = []
    for e in sorted(os.listdir(d)):
        if grep and grep not in e:
            continue
        r = read_run(os.path.join(d, e))
        m = r.get("manifest", {})
        if slurm_job is not None:
            if job_of_id(e) != str(slurm_job) or job_of_manifest(m) != str(slurm_job):
                continue
        if name is not None and m.get("name") != name:
            continue
        st = r.get("status", {}).get("status", "?")
        if completed and st != "completed":
            continue
        if status and st != status:
            continue
        out.append((e, st, r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--completed", action="store_true", help="print only completed run dirs (selection format)")
    ap.add_argument("--grep", default=None, help="substring of the experiment id (convenience only)")
    ap.add_argument("--slurm_job", default=None, help="exact Slurm job id (or <array job>_<task>)")
    ap.add_argument("--name", default=None, help="exact run name")
    ap.add_argument("--expect_one", action="store_true", help="exit 3 unless exactly one run matches")
    ap.add_argument("--expect_some", action="store_true", help="exit 3 if no run matches")
    a = ap.parse_args()
    runs = select(a.stage, a.completed, a.grep, a.slurm_job, a.name)
    if runs is None:
        print(f"no stage directory {os.path.join(runs_root(), a.stage)}", file=sys.stderr)
        sys.exit(3 if (a.expect_one or a.expect_some) else 1)
    for e, st, r in runs:
        if a.completed:
            print(os.path.join(a.stage, e))
        else:
            print(f"{st:10s} {e}  {r.get('status', {}).get('error', '') or ''}"[:220])
    if a.expect_one and len(runs) != 1:
        print(f"expected exactly 1 matching run, found {len(runs)}", file=sys.stderr)
        sys.exit(3)
    if a.expect_some and not runs:
        print("expected at least 1 matching run, found none", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
