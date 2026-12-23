#!/usr/bin/env python
"""
plan_bench.py -- prints one shell command per (trial, method) for a memory or timing benchmark,
with the method order randomised per trial (balanced over all permutations, seeded) so that slow
drifts of the GPU (clocks, temperature, neighbours) do not systematically favour one method.

All methods of trial t receive the same input chunks (trial t -> chunks [t*S, (t+1)*S)).

  python scripts/plan_bench.py --trials 10 --methods lora,longlora,jenga --seed 7 -- \
      --stage s4_bench_pubmed --purpose memory --model_family llama ... (all other bench_step.py args)
"""
import argparse
import itertools
import os
import random
import shlex
import sys


def main():
    if "--" not in sys.argv:
        sys.exit("usage: plan_bench.py [plan args] -- [bench_step.py args]")
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--first_trial", type=int, default=0)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--python", default="python")
    a = ap.parse_args(sys.argv[1:i])
    rest = sys.argv[i + 1:]
    methods = a.methods.split(",")
    perms = list(itertools.permutations(methods))
    rng = random.Random(a.seed)
    order = []
    while len(order) < a.trials:
        block = perms[:]
        rng.shuffle(block)
        order.extend(block)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_step.py")
    for t in range(a.first_trial, a.first_trial + a.trials):
        for m in order[t - a.first_trial]:
            print(" ".join([a.python, shlex.quote(script), *map(shlex.quote, rest), "--method", m, "--trial", str(t)]))


if __name__ == "__main__":
    main()
