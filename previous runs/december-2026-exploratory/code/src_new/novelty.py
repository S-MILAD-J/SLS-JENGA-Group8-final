"""
novelty.py -- our changes to HOW MANY blocks Jenga keeps in each layer (ideas 2 and 3).

Original Jenga (modeling_llama.py): layers 15..30 always keep the same share of the
64-token blocks (config.sparse = 0.4). Here the share can instead depend on the layer
(idea 2) or on the text (idea 3). Which rule is used is chosen with an environment
variable, so the same code can run every method:

    export JENGA_MODE=fixed      # original Jenga: always config.sparse (0.4)        [default]
    export JENGA_MODE=gradual    # idea 2a: exponential decrease over the layers
    export JENGA_MODE=linear     # idea 2b: linear decrease over the layers
    export JENGA_MODE=adaptive   # idea 3: keep blocks until 90% of the predicted score is covered
    export JENGA_LOG=1           # optional: print how many blocks every layer keeps
    export JENGA_SPARSE=0.45     # optional: change the share kept by 'fixed' (default config.sparse = 0.4),
                                 # e.g. to compare 'fixed' with 'adaptive' at the same budget (~0.44)

The settings below were chosen so that gradual and linear keep on average about the
same share as fixed (0.396 and 0.392 vs 0.391 with 64 blocks), so the comparison is fair.

Used by src/jenga/models/modeling_llama.py and by blythe/tools/eval_predictor.py, so the
experiment and the analysis use exactly the same rule.
"""
import math
import os

import torch

MODES = ("fixed", "gradual", "linear", "adaptive")


GRADUAL_R_START, GRADUAL_R_MIN, GRADUAL_LAM = 0.7, 0.2, 0.15

LINEAR_R_START, LINEAR_R_MIN = 0.6, 0.2

ADAPTIVE_PERCENTAGE, ADAPTIVE_LOWER_B, ADAPTIVE_UPPER_B = 0.9, 0.2, 0.8


def get_mode():
    mode = os.environ.get("JENGA_MODE", "fixed")
    if mode not in MODES:
        raise ValueError(f"Unknown JENGA_MODE: {mode} (use one of {MODES})")
    return mode


def choose_num_blocks(sum_q, layer_idx, sparse, first_layer=15, last_layer=30, mode=None):
    """
    How many blocks this layer keeps (only called for layers that drop tokens).
    sum_q : [1, n_blocks] predicted importance of every block (batch size 1, as in the repo)
    sparse: config.sparse, the original fixed share (0.4)
    """
    mode = mode or get_mode()
    n_blocks = sum_q.size(1)
    if mode == "fixed":

        sparse = float(os.environ.get("JENGA_SPARSE", sparse))
        q_len_now = int(n_blocks * sparse)
    elif mode == "gradual":

        step = layer_idx - first_layer
        ratio = GRADUAL_R_MIN + (GRADUAL_R_START - GRADUAL_R_MIN) * math.exp(-GRADUAL_LAM * step)
        q_len_now = int(n_blocks * ratio)
    elif mode == "linear":

        step = layer_idx - first_layer
        ratio = LINEAR_R_START - (LINEAR_R_START - LINEAR_R_MIN) * step / (last_layer - first_layer)
        q_len_now = int(n_blocks * ratio)
    elif mode == "adaptive":

        sorted_scores, _ = torch.sort(sum_q, dim=-1, descending=True)

        sorted_scores = sorted_scores.float().clamp(min=0)
        cum = torch.cumsum(sorted_scores, dim=-1)
        total = cum[0, -1]
        q_len_now = int((cum < ADAPTIVE_PERCENTAGE * total).sum() + 1)
        min_k = int(n_blocks * ADAPTIVE_LOWER_B)
        max_k = int(n_blocks * ADAPTIVE_UPPER_B)
        if q_len_now < min_k:
            q_len_now = min_k
        elif q_len_now > max_k:
            q_len_now = max_k
    else:
        raise ValueError(f"Unknown JENGA_MODE: {mode}")
    return max(1, min(q_len_now, n_blocks))


def log_kept(layer_idx, q_len_now, n_blocks):
    if os.environ.get("JENGA_LOG") == "1":
        print(f"JENGA_LOG mode={get_mode()} layer={layer_idx} kept={q_len_now} of={n_blocks}", flush=True)
