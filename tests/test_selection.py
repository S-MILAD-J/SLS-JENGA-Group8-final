import math

import pytest
import torch

from jrepro.selection import AdaptivePolicy, GradualPolicy, LinearPolicy, matched_sparse
from conftest import needs_jenga


def brute_adaptive(scores, cov, lo, hi):
    s = sorted([max(0.0, float(x)) for x in scores], reverse=True)
    tot = sum(s)
    acc, k = 0.0, 0
    for x in s:
        if acc >= cov * tot:
            break
        acc += x
        k += 1
    k = max(k, 1)
    n = len(s)
    return min(max(k, int(n * lo)), int(n * hi))


@pytest.mark.parametrize("seed", range(20))
def test_adaptive_matches_bruteforce(seed):
    g = torch.Generator().manual_seed(seed)
    n = 128
    scores = torch.randn(1, n, generator=g) * torch.rand(1, generator=g) * 10 + (seed % 3)
    pol = AdaptivePolicy(0.9, 0.2, 0.8)
    k = pol(scores, 20, 0.4)

    s = torch.sort(scores.float().clamp(min=0), descending=True).values[0]
    c = torch.cumsum(s, 0)
    k_ref = int((c < 0.9 * c[-1]).sum()) + 1
    k_ref = min(max(k_ref, int(n * 0.2)), int(n * 0.8))
    assert k == k_ref
    assert int(n * 0.2) <= k <= int(n * 0.8)


def test_adaptive_bound_flags():
    pol = AdaptivePolicy(0.9, 0.2, 0.8)
    peaked = torch.zeros(1, 64)
    peaked[0, 3] = 100.0
    assert pol(peaked, 15, 0.4) == int(64 * 0.2) and pol.last_flag == "min"
    flat = torch.ones(1, 64)
    assert pol(flat, 15, 0.4) == int(64 * 0.8) and pol.last_flag == "max"


def test_gradual_linear_constants_unchanged_from_previous_project():

    s = torch.zeros(1, 64)
    assert [GradualPolicy()(s, l, 0.4) for l in (15, 16, 17)] == [44, 40, 36]
    assert [LinearPolicy()(s, l, 0.4) for l in (15, 16, 17)] == [38, 36, 34]


@pytest.mark.parametrize("n", [64, 128, 256])
def test_matched_sparse_reproduces_rounded_mean(n):
    for mean in [10.2, 25.5, 51.49, 56.7, 0.3, n + 5.0]:
        s, k = matched_sparse(mean, n)
        assert int(n * s) == k == max(1, min(int(round(mean)), n))


@needs_jenga
def test_hook_default_is_authors_expression():
    from jenga import selection_hook
    from jrepro.selection import install, uninstall
    uninstall()
    for n in (64, 128, 256):
        for sp in (0.4, 0.1, 0.45, 0.7):
            assert selection_hook.num_blocks(torch.zeros(1, n), 20, sp) == int(n * sp)
    calls = []
    install(None, lambda l, k, n: calls.append((l, k, n)))
    assert selection_hook.num_blocks(torch.zeros(1, 128), 17, 0.4) == 51
    assert calls == [(17, 51, 128)]
    uninstall()
