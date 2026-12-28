import numpy as np

from ..data.segments import bounds, grid_to_points, points_to_grid, shifted_bounds, straighten, straighten_mask
from ..data.vocabulary import compute_H
from ..models.hmodels import SmoothedMhat, fit_mhat
from .scorer import with_mhat


def consensus(d_total, d_resid):
    same = np.sign(d_total) == np.sign(d_resid)
    return np.where(same, np.sign(d_resid) * np.minimum(np.abs(d_total), np.abs(d_resid)), 0.0)


def perturbed_copies(Pi, J, L):
    b = bounds(L, J)
    bs = shifted_bounds(L, J)
    out = [Pi]
    for j in range(J):
        out.append(straighten(Pi, j, b))
    for j in range(J):
        keep = np.zeros(J, bool)
        keep[j] = True
        out.append(straighten_mask(Pi, keep, b))
    out.append(straighten_mask(Pi, np.zeros(J, bool), b))
    for j in range(len(bs) - 1):
        out.append(straighten(Pi, j, bs))
    return out


def evaluate(scorer, P, T, idx, J, L):
    X = []
    for i in idx:
        X.extend(perturbed_copies(P[i], J, L))
    per = len(X) // len(idx)
    X = np.stack(X)
    Tx = np.repeat(T[idx], per)
    s = scorer.s(X, Tx)
    H = scorer.H(X, Tx)
    return {"s": s.reshape(len(idx), per), "H": H, "n": len(idx), "per": per, "J": J}


def parts(V, J):
    return {"v0": V[:, 0], "loo": V[:, 1:1 + J], "keep": V[:, 1 + J:1 + 2 * J], "empty": V[:, 1 + 2 * J],
            "shift": V[:, 2 + 2 * J:]}


def raw_parts(ev):
    return parts(ev["s"], ev["J"])


def resid_parts(ev, mhat):
    m = mhat.predict(ev["H"]).reshape(ev["n"], ev["per"])
    return parts(ev["s"] - m, ev["J"])


def need(c):
    return c["v0"][:, None] - c["loo"]


def suff(c):
    return c["keep"] - c["empty"][:, None]


def shift_need(c):
    return c["v0"][:, None] - c["shift"]


def combine(nd, sh, sf, ws, wk, L, J):
    b = bounds(L, J)
    bs = shifted_bounds(L, J)
    pts = (grid_to_points(nd, b, L) + ws * grid_to_points(sh, bs, L)) / (1.0 + ws)
    return points_to_grid(pts, b) + wk * sf


def lite_sg(raw, res, ws, wk, L, J):
    nd = consensus(need(raw), need(res))
    sh = consensus(shift_need(raw), shift_need(res))
    sf = consensus(suff(raw), suff(res))
    return combine(nd, sh, sf, ws, wk, L, J)


def lite_single(c, ws, wk, L, J):
    return combine(need(c), shift_need(c), suff(c), ws, wk, L, J)


def lite_ck(raw, res, wk):
    return consensus(need(raw), need(res)) + wk * consensus(suff(raw), suff(res))


def greedy_deletion(scorer, P, T, idx, J, L, K):
    b = bounds(L, J)
    n = len(idx)
    st_c, s_c = scorer.st(P[idx], T[idx])
    sign = np.where(s_c >= 0, 1.0, -1.0)
    alive = np.ones((n, J), bool)
    order = np.zeros((n, K), int)
    drop = np.zeros((n, K))
    for k in range(K):
        X = []
        who = []
        for i, a in enumerate(idx):
            for j in np.where(alive[i])[0]:
                m = alive[i].copy()
                m[j] = False
                X.append(straighten_mask(P[a], m, b))
                who.append((i, j))
        Tx = np.array([T[idx[i]] for i, _ in who])
        st1, s1 = scorer.st(np.stack(X), Tx)
        best = np.full(n, -np.inf)
        best_j = np.zeros(n, int)
        next_st = st_c.copy()
        next_s = s_c.copy()
        for q, (i, j) in enumerate(who):
            dt = np.array([(s_c[i] - s1[q]) * sign[i]])
            dr = np.array([(st_c[i] - st1[q]) * sign[i]])
            v = consensus(dt, dr)[0]
            if v > best[i]:
                best[i] = v
                best_j[i] = j
                next_st[i] = st1[q]
                next_s[i] = s1[q]
        order[:, k] = best_j
        drop[:, k] = best
        alive[np.arange(n), best_j] = False
        st_c = next_st
        s_c = next_s
    return order, drop, sign


def add_greedy(M, order, drop, sign, w):
    out = M.copy()
    scale = np.abs(M).max(1) / np.maximum(np.abs(drop).max(1), 1e-9)
    for i in range(len(M)):
        for k, j in enumerate(order[i]):
            if drop[i, k] > 0:
                out[i, j] += w * sign[i] * drop[i, k] * scale[i]
    return out


def perturbation_aware_mhat(bb, tier, P, T, donors, J, L, n_aug, seed=0):
    rng = np.random.default_rng(seed + 2027)
    b = bounds(L, J)
    bs = shifted_bounds(L, J)
    C = np.asarray(donors)
    sub = np.sort(rng.choice(C, size=min(int(n_aug), len(C)), replace=False))
    X = []
    Tx = []
    for i in sub:
        X.append(straighten(P[i], int(rng.integers(J)), b))
        keep = np.zeros(J, bool)
        keep[int(rng.integers(J))] = True
        X.append(straighten_mask(P[i], keep, b))
        X.append(straighten(P[i], int(rng.integers(len(bs) - 1)), bs))
        Tx += [T[i]] * 3
    X = np.stack(X).astype(np.float32)
    Tx = np.asarray(Tx)
    H0, _ = compute_H(P[C], T[C], tier)
    H1, _ = compute_H(X, Tx, tier)
    s0 = bb.s(P[C], T[C])
    s1 = bb.s(X, Tx)
    mhat, r2 = fit_mhat(np.concatenate([H0, H1]), np.concatenate([s0, s1]), seed)
    info = {"n_aug": int(len(sub)), "calls_once": int(len(X)), "r2_cv": float(r2)}
    return mhat, info


def main_key(params):
    if params["mhat_aug"]:
        return "pam"
    return "base"


def ours_specs(cfg, methods):
    main = cfg["ours"]
    ws = main["shift_weight"]
    wk = main["keep_weight"]
    key = main_key(main)
    sigma = cfg["mhat_smooth_sigma"]
    specs = {}
    candidates = cfg["dev"]["candidates"]
    for m in methods:
        if m == "ours_lite_sg":
            specs[m] = ("sg", ws, wk, key, sigma)
        elif m == "ours_v18":
            specs[m] = ("sg", 0.5, 0.25, "base", sigma)
        elif m == "ours_nosmooth":
            specs[m] = ("sg", ws, wk, key, 0.0)
        elif m.startswith("ours_mhat_"):
            specs[m] = ("sg", ws, wk, m[len("ours_mhat_"):], sigma)
        elif cfg.get("stage") == "dev" and m in candidates:
            c = candidates[m]
            specs[m] = ("sg", c["shift_weight"], c["keep_weight"], main_key(c), sigma)
    sens = cfg.get("sensitivity") or {}
    for w in sens.get("shift_weight", []):
        specs["ours_sens_ws%g" % w] = ("sg", w, wk, key, sigma)
    for w in sens.get("keep_weight", []):
        specs["ours_sens_wk%g" % w] = ("sg", ws, w, key, sigma)
    for sg in sens.get("mhat_smooth_sigma", []):
        specs["ours_sens_sig%g" % sg] = ("sg", ws, wk, key, sg)
    extra = {"ours_lite_sg_raw": "raw", "ours_lite_sg_res": "res", "ours_lite_ck": "ck", "ours_removal": "removal",
             "ours_noresid": "noresid", "ours_lite_sgg": "sgg"}
    for m, kind in extra.items():
        if m in methods:
            specs[m] = (kind,)
    return specs


def calls_per_trajectory(kind, J, K):
    full = 3 * J + 3
    if kind == "ck":
        return 2 * J + 2
    if kind in ("removal", "noresid"):
        return J + 1
    if kind == "sgg":
        return full + 1 + sum(J - k for k in range(K))
    return full


def explain_ours(cfg, scorer, mhats, P, T, idx, donors, methods):
    import time
    specs = ours_specs(cfg, methods)
    if not specs:
        return {}, {}, {}, {}
    J = cfg["J"]
    L = cfg["L"]
    main = cfg["ours"]
    sigma0 = cfg["mhat_smooth_sigma"]
    K_smooth = cfg["mhat_smooth_K"]
    Href, _ = compute_H(P[donors], T[donors], scorer.tier)
    t0 = time.time()
    ev = evaluate(scorer, P, T, idx, J, L)
    raw = raw_parts(ev)
    resid_cache = {}
    key0 = main_key(main)

    def resid(key, sigma):
        if (key, sigma) not in resid_cache:
            mhat = mhats[key]
            if sigma > 0:
                mhat = SmoothedMhat(mhat, Href, sigma, K_smooth)
            resid_cache[(key, sigma)] = resid_parts(ev, mhat)
        return resid_cache[(key, sigma)]

    main_res = resid(key0, sigma0)
    imps = {}
    cost = {}
    runtime = {}
    n = len(idx)
    for m, spec in specs.items():
        kind = spec[0]
        if kind == "sg":
            imps[m] = lite_sg(raw, resid(spec[3], spec[4]), spec[1], spec[2], L, J)
        elif kind == "raw":
            imps[m] = lite_single(raw, main["shift_weight"], main["keep_weight"], L, J)
        elif kind == "res":
            imps[m] = lite_single(main_res, main["shift_weight"], main["keep_weight"], L, J)
        elif kind == "ck":
            imps[m] = lite_ck(raw, main_res, main["keep_weight"])
        elif kind == "removal":
            imps[m] = need(resid(key0, 0.0))
        elif kind == "noresid":
            imps[m] = need(raw)
        if m == "ours_lite_sg":
            runtime[m] = time.time() - t0
        cost[m] = n * calls_per_trajectory(kind, J, cfg["greedy_K"])
    if "ours_lite_sgg" in specs:
        base_sg = lite_sg(raw, main_res, main["shift_weight"], main["keep_weight"], L, J)
        sm = with_mhat(scorer, SmoothedMhat(mhats[key0], Href, sigma0, K_smooth))
        order, drop, sign = greedy_deletion(sm, P, T, idx, J, L, cfg["greedy_K"])
        imps["ours_lite_sgg"] = add_greedy(base_sg, order, drop, sign, cfg["greedy_weight"])
        scorer.calls += sm.calls
    total = need(raw)
    beyond = consensus(total, need(main_res))
    extra = {"ours_dec_total": total, "ours_dec_H": total - beyond, "ours_dec_beyond": beyond}
    return imps, cost, runtime, extra
