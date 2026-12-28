import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ..models.hmodels import fit_mhat
from . import stats


def one_per_group(groups, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) > 1:
            keep.append(idx[rng.integers(len(idx))])
        else:
            keep.append(idx[0])
    return np.sort(np.asarray(keep))


def match_pairs(Z, y, groups, c_summary, c_all, seed):
    keep = one_per_group(groups, seed)
    i1 = keep[y[keep] == 1]
    i0 = keep[y[keep] == 0]
    if len(i1) == 0 or len(i0) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    D = np.sqrt(((Z[i1][:, None, :] - Z[i0][None, :, :]) ** 2).mean(-1))
    S = np.abs(Z[i1][:, None, :2] - Z[i0][None, :, :2]).max(-1)
    bad = (groups[i1][:, None] == groups[i0][None, :]) | (S > c_summary) | (D > c_all)
    r, c = linear_sum_assignment(np.where(bad, 1e6 + D, D))
    ok = ~bad[r, c]
    pairs = np.stack([i1[r[ok]], i0[c[ok]]], axis=1)
    return pairs, D[r, c][ok]


def smd(X, y, pairs):
    s1 = X[y == 1].var(0)
    s0 = X[y == 0].var(0)
    sd = np.sqrt((s1 + s0) / 2)
    if len(pairs) == 0:
        return np.full(X.shape[1], np.nan)
    diff = np.abs(X[pairs[:, 0]].mean(0) - X[pairs[:, 1]].mean(0))
    return np.where(sd > 1e-12, diff / np.maximum(sd, 1e-12), 0.0)


def prune_to_balance(pairs, dist, X1, X0, sd, target, min_pairs):
    keep = np.ones(len(pairs), bool)
    dropped = 0
    while keep.sum() > min_pairs:
        d = X1[keep] - X0[keep]
        smd_k = np.abs(d.mean(0)) / sd
        if smd_k.max() < target:
            break
        k = int(np.argmax(smd_k))
        sign = np.sign(d[:, k].mean())
        idx = np.where(keep)[0]
        worst = idx[int(np.argmax(sign * d[:, k]))]
        keep[worst] = False
        dropped += 1
    return pairs[keep], dist[keep], dropped


def zstd(X, ref):
    mu = ref.mean(0)
    sd = ref.std(0)
    return (X - mu) / np.where(sd > 1e-12, sd, 1.0)


def choose_caliper(Z, Zp, y, groups, E, cfg, seed):
    c_all = cfg["match"]["caliper_all"]
    best = None
    for c in cfg["match"]["caliper_seq"]:
        pairs, dist = match_pairs(Z[E], y[E], groups[E], c, c_all, seed)
        m = len(pairs)
        if m:
            spm = float(np.nanmax(smd(Zp[E], y[E], pairs)))
        else:
            spm = float("inf")
        cand = (c, pairs, dist, spm)
        if m >= cfg["min_pairs"] and spm < cfg["smd_max"]:
            return cand
        if best is None or (m >= cfg["min_pairs"] and best[3] >= cfg["smd_max"] and spm < best[3]):
            best = cand
    return best


def matched_test(s, H, y, groups, E, C, gB_s, top, cfg, seed):
    mhat, r2 = fit_mhat(H[C], s[C], seed)
    mh = mhat.predict(H)
    Z = np.column_stack([mh, gB_s, H[:, top]])
    Z = zstd(Z, Z[C])
    Zp = np.column_stack([mh, gB_s])
    c_used, pairs, dist, spm = choose_caliper(Z, Zp, y, groups, E, cfg, seed)
    n_pruned = 0
    if len(pairs) > cfg["min_pairs"] and spm >= cfg["smd_max"]:
        ZpE = Zp[E]
        sdp = np.sqrt((ZpE[y[E] == 1].var(0) + ZpE[y[E] == 0].var(0)) / 2)
        pairs, dist, n_pruned = prune_to_balance(pairs, dist, ZpE[pairs[:, 0]], ZpE[pairs[:, 1]],
                                                 np.where(sdp > 1e-12, sdp, 1.0), cfg["smd_max"], cfg["min_pairs"])
        if len(pairs):
            spm = float(np.nanmax(smd(ZpE, y[E], pairs)))
        else:
            spm = float("inf")
    st = s - mh
    m = len(pairs)
    pe = E[pairs] if m else np.zeros((0, 2), int)
    nan = float("nan")
    W = stats.wins(st[pe[:, 0]], st[pe[:, 1]], seed) if m else 0
    W_raw = stats.wins(s[pe[:, 0]], s[pe[:, 1]], seed) if m else 0
    sm = smd(H[E], y[E], pairs) if m else np.full(H.shape[1], np.nan)
    out = {
        "m": m,
        "W": W,
        "A": W / m if m else nan,
        "mhat_R2": r2,
        "caliper_used": c_used,
        "n_pruned": int(n_pruned),
        "A_raw": W_raw / m if m else nan,
        "p_sign_raw": stats.p_binom_ge(W_raw, m, 0.5) if m else nan,
        "smd_prog_max": spm if m else nan,
        "smd_frac_over_0.1": float(np.mean(sm > 0.1)) if m else nan,
        "smd_max": float(np.nanmax(sm)) if m else nan,
        "smd_mean": float(np.nanmean(sm)) if m else nan,
        "n1_E": int((y[E] == 1).sum()),
        "n0_E": int((y[E] == 0).sum()),
    }
    return out, pe, dist, mhat


def detect(s, H, y, groups, E, C, gB_s, top, cfg, seed, nc_scores):
    res, pe, dist, mhat = matched_test(s, H, y, groups, E, C, gB_s, top, cfg, seed)
    alpha = cfg["alpha"]
    controls = {}
    for kind, sH in nc_scores.items():
        r, _, _, _ = matched_test(sH, H, y, groups, E, C, gB_s, top, cfg, seed)
        r["A_upper"] = stats.cp_upper_one_sided(r["W"], r["m"], 1 - alpha / 2)
        r["acc"] = float(np.mean((sH[E] > 0) == y[E]))
        controls[kind] = r
    res["neg_controls"] = controls
    uppers = [v["A_upper"] for v in controls.values() if np.isfinite(v["A_upper"])]
    delta = max(uppers) if uppers else float("nan")
    m = res["m"]
    W = res["W"]
    res["delta"] = delta
    res["p_sign"] = stats.p_binom_ge(W, m, 0.5)
    res["p_delta"] = stats.p_binom_ge(W, m, delta) if np.isfinite(delta) else float("nan")
    res["A_ci"] = stats.cp_interval(W, m) if m else (float("nan"), float("nan"))
    res["A_min_detectable"] = stats.min_detectable_A(m, delta, alpha / 2)
    res["gamma_star"] = stats.gamma_star(W, m, alpha)
    res["L1"] = bool(m >= cfg["min_pairs"] and res["smd_prog_max"] < cfg["smd_max"]
                     and res["p_sign"] <= alpha and res["p_delta"] <= alpha / 2)
    res["checks"] = {"enough_pairs": m >= cfg["min_pairs"],
                     "balanced_prognostic": bool(res["smd_prog_max"] < cfg["smd_max"]),
                     "mhat_R2_negctrl_hgb": controls["hgb"]["mhat_R2"]}
    return res, pe, dist, mhat


def invisibility_auc(H, chir, train, test, seed):
    yc = (np.asarray(chir) > 0).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(H[train], yc[train])
    return float(roc_auc_score(yc[test], clf.predict_proba(H[test])[:, 1]))


def reliance(bb, data, s, E, T, gate):
    ch = data["chir"][E]
    d = (s[E] - bb.s(data["P_flip"][E], T[E])) * ch
    frac = float(np.mean(d > 0))
    return {"effect_logit": float(np.mean(d) / 2), "frac_correct_dir": frac, "gate": gate, "uses_new": bool(frac >= gate)}
