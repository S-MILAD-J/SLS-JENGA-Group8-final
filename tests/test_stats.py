import math

import numpy as np

from jrepro.stats import describe, paired


def test_describe_matches_numpy():
    v = [3.1, 2.9, 3.4, 3.0, 3.3]
    d = describe(v)
    assert d["n"] == 5
    assert math.isclose(d["mean"], np.mean(v))
    assert math.isclose(d["sd"], np.std(v, ddof=1))
    h = 2.776 * np.std(v, ddof=1) / math.sqrt(5)
    assert math.isclose(d["ci95_low"], np.mean(v) - h, rel_tol=1e-9)


def test_no_ci_below_three():
    d = describe([1.0, 2.0])
    assert "sd" in d and "ci95_low" not in d
    assert "sd" not in describe([1.0])


def test_paired_uses_common_keys_only():
    p = paired({1: 10.0, 2: 12.0, 3: 11.0}, {1: 9.0, 2: 11.5, 4: 1.0})
    assert p["keys"] == [1, 2]
    assert math.isclose(p["diff"]["mean"], -0.75)
