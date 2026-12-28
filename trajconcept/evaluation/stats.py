import numpy as np
from scipy.stats import beta, binom


def wins(st_a, st_b, seed):
    rng = np.random.default_rng(seed)
    greater = st_a > st_b
    tie = np.isclose(st_a, st_b, rtol=0, atol=1e-12)
    coin = rng.random(len(st_a)) < 0.5
    return int(np.sum(np.where(tie, coin, greater)))


def p_binom_ge(W, m, p0):
    if m == 0:
        return float("nan")
    return float(binom.sf(W - 1, m, p0))


def cp_interval(W, m, level=0.95):
    a = 1 - level
    lo = 0.0 if W == 0 else float(beta.ppf(a / 2, W, m - W + 1))
    hi = 1.0 if W == m else float(beta.ppf(1 - a / 2, W + 1, m - W))
    return lo, hi


def cp_upper_one_sided(W, m, level):
    if m == 0:
        return float("nan")
    if W == m:
        return 1.0
    return float(beta.ppf(level, W + 1, m - W))


def gamma_star(W, m, alpha):
    if m == 0 or p_binom_ge(W, m, 0.5) > alpha:
        return 1.0
    lo = 1.0
    hi = 50.0
    if p_binom_ge(W, m, hi / (1 + hi)) <= alpha:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p_binom_ge(W, m, mid / (1 + mid)) <= alpha:
            lo = mid
        else:
            hi = mid
    return lo


def min_detectable_A(m, delta, alpha):
    if m == 0 or not np.isfinite(delta):
        return float("nan")
    for W in range(m + 1):
        if p_binom_ge(W, m, delta) <= alpha:
            return W / m
    return float("nan")


def bootstrap_mean(x, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=x, minlength=len(ug))
    counts = np.bincount(inv, minlength=len(ug)).astype(float)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        bs[b] = sums[k].sum() / counts[k].sum()
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = (np.sum(bs <= 0) + 1) / (n_boot + 1)
    return float(x.mean()), float(lo), float(hi), float(p)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = running
    return adj
