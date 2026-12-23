import math


_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]


def t975(df):
    if df < 1:
        return float("nan")
    return _T975[df - 1] if df <= 30 else 1.96


def describe(values, ci_min_n=3):
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(v)
    out = {"n": n, "values": v}
    if n == 0:
        return out
    m = sum(v) / n
    out.update(mean=m, min=min(v), max=max(v))
    if n >= 2:
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
        out["sd"] = sd
        out["cv"] = sd / m if m else float("nan")
        if n >= ci_min_n:
            h = t975(n - 1) * sd / math.sqrt(n)
            out["ci95_low"], out["ci95_high"] = m - h, m + h
    return out


def paired(a, b):
    keys = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in keys]
    r = [b[k] / a[k] for k in keys if a[k]]
    return {"keys": keys, "diff": describe(d), "ratio": describe(r)}


def fmt(d, digits=3, key="mean"):
    if not d or d.get("n", 0) == 0:
        return "n/a"
    s = f"{d[key]:.{digits}f}"
    if "sd" in d:
        s += f" ± {d['sd']:.{digits}f}"
    s += f" (n={d['n']})"
    return s
