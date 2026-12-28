from itertools import combinations

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from ..data.segments import bounds, splice_similarity, straighten
from ..data.vocabulary import compute_H
from .ranking import rank_desc, stable

MODES = ["straighten", "noise", "donor"]
ORACLE_MAX_J = 8


def is_signed(method):
    return method.startswith(("ours_", "kernelshap", "lime")) or method == "timing_signed" or method.startswith("ace")


def relevance_for_pred(method, imp, yhat):
    if is_signed(method):
        return np.where(yhat[:, None] == 1, imp, -imp)
    return np.abs(imp)


def pred_prob(s, yhat):
    return np.where(yhat == 1, expit(s), expit(-s))


def mean_spearman(M, D, n):
    vals = []
    for mode in MODES:
        for i in range(n):
            a = stable(np.abs(M[i]))
            if np.std(a) > 0 and np.std(D[mode][i]) > 0:
                vals.append(spearmanr(a, D[mode][i])[0])
    if vals:
        return float(np.nanmean(vals))
    return float("nan")


class DonorBank:
    def __init__(self, P, donors, J, L):
        b = bounds(L, J)
        self.segs = []
        for i in donors:
            for j in range(J):
                self.segs.append(P[i, b[j]:b[j + 1] + 1].astype(float))


class Perturber:
    def __init__(self, P, idx, bank, J, L, noise_sd, draws, rng):
        self.P = P
        self.idx = idx
        self.bank = bank
        self.b = bounds(L, J)
        self.noise_sd = noise_sd
        n = len(idx)
        self.rms = np.array([np.sqrt(((P[i] - P[i].mean(0)) ** 2).sum(1).mean()) for i in idx])
        self.noise = rng.standard_normal((n, draws, L, 2))
        self.donor = rng.integers(0, len(bank.segs), (n, draws, J))
        self.draws = {"straighten": 1, "noise": draws, "donor": draws}

    def apply(self, i, mode, d, S):
        b = self.b
        X = self.P[self.idx[i]].astype(np.float64).copy()
        for j in S:
            if mode == "straighten":
                X = straighten(X, j, b)
            elif mode == "noise":
                X[b[j] + 1:b[j + 1]] += self.noise_sd * self.rms[i] * self.noise[i, d, b[j] + 1:b[j + 1]]
            else:
                X = splice_similarity(X, self.bank.segs[self.donor[i, d, j]], j, b)
        return X


def top_set(R, i, k):
    return tuple(sorted(R[i, :k].tolist()))


def fidelity_suite(imps_ab, scorer, P, T, idx, bank, J, L, fid, seed, leak_model=None, curve_methods=None):
    K = fid["K"]
    rng = np.random.default_rng(seed)
    n = len(idx)
    st0, s0 = scorer.st(P[idx], T[idx])
    yhat = (s0 > 0).astype(int)
    sgn = np.where(yhat == 1, 1.0, -1.0)
    p0 = pred_prob(s0, yhat)
    pert = Perturber(P, idx, bank, J, L, fid["noise_sd"], fid["draws"], rng)
    tieb = rng.random((n, J))
    rankings = {}
    for m, M in imps_ab.items():
        rankings[m] = rank_desc(relevance_for_pred(m, M, yhat), tieb)
    rankings["random"] = np.argsort(rng.random((n, J)), axis=1)
    subsets = {}
    if J <= ORACLE_MAX_J:
        subsets = {k: [tuple(c) for c in combinations(range(J), k)] for k in range(1, K + 1)}
    curve_set = [m for m in (curve_methods or []) if m in rankings]
    if curve_set:
        curve_set.append("random")
    sets ={i: set() for i in range(n)}
    for i in range(n):
        for j in range(J):
            sets[i].add((j,))
        for Ss in subsets.values():
            for S in Ss:
                sets[i].add(S)
        for m, R in rankings.items():
            for k in range(1, K + 1):
                sets[i].add(top_set(R, i, k))
        for m in curve_set:
            for k in range(K + 1, J + 1):
                sets[i].add(top_set(rankings[m], i, k))
    keys = []
    for i in range(n):
        for S in sets[i]:
            for mode in MODES:
                for d in range(pert.draws[mode]):
                    keys.append((i, mode, d, S))
    keys.sort()
    cache = {}
    H_single = {}
    for c0 in range(0, len(keys), 4096):
        chunk = keys[c0:c0 + 4096]
        X = np.stack([pert.apply(i, mode, d, S) for (i, mode, d, S) in chunk]).astype(np.float32)
        Tx = T[idx][[key[0] for key in chunk]]
        st1, s1, H1 = scorer.st_H(X, Tx)
        for q, key in enumerate(chunk):
            cache[key] = (float(s1[q]), float(st1[q]))
            if len(key[3]) == 1:
                H_single[key] = np.asarray(H1[q], np.float64)

    def value(i, mode, S, which):
        return np.mean([cache[(i, mode, d, S)][which] for d in range(pert.draws[mode])])

    def prob(i, mode, S):
        return np.mean([pred_prob(np.array(cache[(i, mode, d, S)][0]), yhat[i]) for d in range(pert.draws[mode])])

    random_imp = rng.random((n, J))
    out = {}
    for m, R in rankings.items():
        res = {}
        for mode in MODES:
            comp = []
            comp_r = []
            for i in range(n):
                for k in range(1, K + 1):
                    S = top_set(R, i, k)
                    comp.append(p0[i] - prob(i, mode, S))
                    comp_r.append(sgn[i] * (st0[i] - value(i, mode, S, 1)))
            res["comp_" + mode] = float(np.mean(comp))
            res["compR_" + mode] = float(np.mean(comp_r))
        res["AOPC_comp"] = float(np.mean([res["comp_" + md] for md in MODES]))
        res["AOPC_comp_resid"] = float(np.mean([res["compR_" + md] for md in MODES]))
        out[m] = res
    for m in curve_set:
        R = rankings[m]
        curve_r = [float(np.mean(sgn * st0))]
        curve_p = [float(np.mean(p0))]
        for k in range(1, J + 1):
            vr = []
            vp = []
            for i in range(n):
                S = top_set(R, i, k)
                vr.append(np.mean([sgn[i] * value(i, mode, S, 1) for mode in MODES]))
                vp.append(np.mean([prob(i, mode, S) for mode in MODES]))
            curve_r.append(float(np.mean(vr)))
            curve_p.append(float(np.mean(vp)))
        out[m]["del_curve_resid_raw"] = curve_r
        out[m]["del_curve_p_raw"] = curve_p
    if leak_model is not None:
        H0, _ = compute_H(P[idx], T[idx], scorer.tier)
        m0 = leak_model.predict(H0)
        D = {}
        for mode in MODES:
            nd = pert.draws[mode]
            keys_single = [(i, mode, d, (j,)) for i in range(n) for j in range(J) for d in range(nd)]
            pred = leak_model.predict(np.stack([H_single[key] for key in keys_single])).reshape(n, J, nd).mean(2)
            D[mode] = np.abs(m0[:, None] - pred)
        for m in rankings:
            M = random_imp if m == "random" else imps_ab[m]
            out[m]["H_leak_rf_rho"] = mean_spearman(M, D, n)
    if not subsets:
        return out
    orc = {}
    for mode in MODES:
        cp_max, cp_mean, cr_max, cr_mean = [], [], [], []
        for i in range(n):
            for k in range(1, K + 1):
                vp = np.array([p0[i] - prob(i, mode, S) for S in subsets[k]])
                vr = np.array([sgn[i] * (st0[i] - value(i, mode, S, 1)) for S in subsets[k]])
                cp_max.append(vp.max())
                cp_mean.append(vp.mean())
                cr_max.append(vr.max())
                cr_mean.append(vr.mean())
        orc["oracle_comp_" + mode] = float(np.mean(cp_max))
        orc["chance_comp_" + mode] = float(np.mean(cp_mean))
        orc["oracle_compR_" + mode] = float(np.mean(cr_max))
        orc["chance_compR_" + mode] = float(np.mean(cr_mean))
    for nm in ("comp", "compR"):
        orc["oracle_" + nm] = float(np.mean([orc["oracle_%s_%s" % (nm, md)] for md in MODES]))
        orc["chance_" + nm] = float(np.mean([orc["chance_%s_%s" % (nm, md)] for md in MODES]))
    out["_oracle"] = orc
    for m in rankings:
        for nm, col in (("comp", "AOPC_comp"), ("compR", "AOPC_comp_resid")):
            den = orc["oracle_" + nm] - orc["chance_" + nm]
            if den > 1e-9:
                out[m][col + "_norm"] = float((out[m][col] - orc["chance_" + nm]) / den)
            else:
                out[m][col + "_norm"] = float("nan")
    return out
