import math

import torch

FIRST_DROP_LAYER, LAST_DROP_LAYER = 15, 30
GRADUAL = dict(r_start=0.7, r_min=0.2, lam=0.15)
LINEAR = dict(r_start=0.6, r_min=0.2)
ADAPTIVE_DEFAULT = dict(coverage=0.9, min_frac=0.2, max_frac=0.8)

POLICIES = ("fixed", "gradual", "linear", "adaptive")


class Policy:
    name = "base"
    last_flag = None

    def describe(self):
        return {"policy": self.name}


class GradualPolicy(Policy):
    name = "gradual"

    def __call__(self, sum_q, layer_idx, sparse):
        s = layer_idx - FIRST_DROP_LAYER
        r = GRADUAL["r_min"] + (GRADUAL["r_start"] - GRADUAL["r_min"]) * math.exp(-GRADUAL["lam"] * s)
        n = sum_q.size(1)
        self.last_flag = None
        return max(1, min(int(n * r), n))

    def describe(self):
        return {"policy": self.name, **GRADUAL}


class LinearPolicy(Policy):
    name = "linear"

    def __call__(self, sum_q, layer_idx, sparse):
        s = layer_idx - FIRST_DROP_LAYER
        r = LINEAR["r_start"] - (LINEAR["r_start"] - LINEAR["r_min"]) * s / (LAST_DROP_LAYER - FIRST_DROP_LAYER)
        n = sum_q.size(1)
        self.last_flag = None
        return max(1, min(int(n * r), n))

    def describe(self):
        return {"policy": self.name, **LINEAR}


class AdaptivePolicy(Policy):
    name = "adaptive"

    def __init__(self, coverage=0.9, min_frac=0.2, max_frac=0.8):
        assert 0 < coverage <= 1 and 0 < min_frac <= max_frac <= 1
        self.coverage, self.min_frac, self.max_frac = coverage, min_frac, max_frac

    def __call__(self, sum_q, layer_idx, sparse):

        n = sum_q.size(1)
        s, _ = torch.sort(sum_q.float(), dim=-1, descending=True)
        s = s.clamp(min=0)
        cum = torch.cumsum(s, dim=-1)
        total = cum[..., -1:]
        k = int((cum < self.coverage * total).sum().item()) + 1
        lo, hi = int(n * self.min_frac), int(n * self.max_frac)
        self.last_flag = None
        if k <= lo:
            self.last_flag = "min" if k < lo else None
            k = max(k, lo)
        if k >= hi:
            self.last_flag = "max" if k > hi else self.last_flag
            k = min(k, hi)
        return max(1, min(k, n))

    def describe(self):
        return {"policy": self.name, "coverage": self.coverage, "min_frac": self.min_frac, "max_frac": self.max_frac}


def make_policy(name, **kw):
    if name == "fixed":
        return None
    if name == "gradual":
        return GradualPolicy()
    if name == "linear":
        return LinearPolicy()
    if name == "adaptive":
        return AdaptivePolicy(**{k: v for k, v in kw.items() if k in ("coverage", "min_frac", "max_frac")})
    raise ValueError(f"unknown policy {name} (use one of {POLICIES})")


def install(policy, recorder=None):
    from jenga import selection_hook
    selection_hook.set_policy(policy)
    selection_hook.set_recorder(recorder)


def uninstall():
    from jenga import selection_hook
    selection_hook.set_policy(None)
    selection_hook.set_recorder(None)


def matched_sparse(mean_kept_blocks, n_blocks):
    k = int(round(mean_kept_blocks))
    k = max(1, min(k, n_blocks))
    s = (k + 0.5) / n_blocks
    assert int(n_blocks * s) == k
    return s, k
