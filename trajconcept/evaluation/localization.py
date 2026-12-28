import numpy as np

from ..data.segments import bounds, segment_sums, window_to_segments
from .ranking import rank_desc, stable


def average_precision(flags_ranked):
    f = np.asarray(flags_ranked, bool)
    n = f.sum()
    if n == 0:
        return float("nan")
    hits = np.cumsum(f)
    return float((hits[f] / (np.flatnonzero(f) + 1)).sum() / n)


def expected_random_ap(k, J):
    if k <= 0:
        return float("nan")
    if J == 1:
        return 1.0
    i = np.arange(1, J + 1)
    return float(np.sum((1 + (k - 1) * (i - 1) / (J - 1)) / i) / J)


def rma(imp, gt):
    a = np.abs(imp)
    total = a.sum()
    if total > 0:
        return float(a[gt].sum() / total)
    return float("nan")


def bh_auc_one(r, g_new, g_H):
    only_new = g_new & ~g_H
    only_H = g_H & ~g_new
    if not only_new.any() or not only_H.any():
        return None
    a = r[only_new][:, None]
    c = r[only_H][None, :]
    return float((a > c).mean() + 0.5 * (a == c).mean())


def mean_bh_auc(R, G_new, G_H):
    vals = []
    for i in range(len(R)):
        v = bh_auc_one(R[i], G_new[i], G_H[i])
        if v is not None:
            vals.append(v)
    if vals:
        return float(np.mean(vals))
    return float("nan")


def truth_masks(data, A, b):
    G_new = np.stack([window_to_segments(data["win_new"][i], b) for i in A])
    if "win_new2" in data:
        G_new = G_new | np.stack([window_to_segments(data["win_new2"][i], b) for i in A])
    G_H = np.stack([window_to_segments(data["win_H"][i], b) for i in A])
    return G_new, G_H


def mean_ap(R, G, rows):
    return float(np.mean([average_precision(G[i][R[i]]) for i in rows]))


def reference_levels(En, G_new, G_H, tieb, J):
    rows_n = np.where(G_new.any(1))[0]
    meta = {}
    if not len(rows_n):
        return meta
    Ro = rank_desc(En, tieb)
    meta["oracle_AUPRC_new"] = mean_ap(Ro, G_new, rows_n)
    meta["random_AUPRC_new"] = float(np.mean([expected_random_ap(int(G_new[i].sum()), J) for i in rows_n]))
    meta["oracle_BH_AUC"] = mean_bh_auc(En, G_new, G_H)
    rows_h = np.where(G_H.any(1))[0]
    if len(rows_h):
        meta["oracle_RMA_H"] = float(np.nanmean([rma(En[i], G_H[i]) for i in rows_h]))
        meta["chance_RMA_H"] = float(np.mean([G_H[i].sum() / J for i in rows_h]))
    return meta


def method_scores(M, G_new, G_H, tieb, meta):
    mass = np.abs(M)
    r = stable(mass)
    res = {}
    rows_n = np.where(G_new.any(1))[0]
    rows_h = np.where(G_H.any(1))[0]
    if len(rows_n):
        R = rank_desc(r, tieb)
        res["AUPRC_new"] = mean_ap(R, G_new, rows_n)
        res["RMA_new"] = float(np.nanmean([rma(mass[i], G_new[i]) for i in rows_n]))
        if "oracle_AUPRC_new" in meta:
            den = max(meta["oracle_AUPRC_new"] - meta["random_AUPRC_new"], 1e-9)
            res["AUPRC_norm"] = (res["AUPRC_new"] - meta["random_AUPRC_new"]) / den
    if len(rows_h):
        res["RMA_H"] = float(np.nanmean([rma(mass[i], G_H[i]) for i in rows_h]))
    res["BH_AUC"] = mean_bh_auc(r, G_new, G_H)
    orc = meta.get("oracle_BH_AUC", np.nan)
    if np.isfinite(orc) and orc > 0.5 + 1e-9:
        res["BH_AUC_norm"] = (res["BH_AUC"] - 0.5) / (orc - 0.5)
    if "RMA_H" in res and "oracle_RMA_H" in meta and meta["chance_RMA_H"] - meta["oracle_RMA_H"] > 1e-9:
        res["RMA_H_norm"] = (meta["chance_RMA_H"] - res["RMA_H"]) / (meta["chance_RMA_H"] - meta["oracle_RMA_H"])
    return res


def localization_suite(imps_a, data, A, J, L, seed):
    b = bounds(L, J)
    G_new, G_H = truth_masks(data, A, b)
    rng = np.random.default_rng(seed)
    tieb = rng.random((len(A), J))
    methods = dict(imps_a)
    methods["random"] = rng.random((len(A), J))
    En = np.stack([segment_sums(data["E_new"][i], b) for i in A])
    meta = reference_levels(En, G_new, G_H, tieb, J)
    out = {"_meta": meta}
    for m, M in methods.items():
        out[m] = method_scores(M, G_new, G_H, tieb, meta)
    return out
