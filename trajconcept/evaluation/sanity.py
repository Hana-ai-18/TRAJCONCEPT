import copy

import numpy as np
import torch
from scipy.stats import spearmanr

from ..explain.baselines import detached_copy
from ..explain.ours import perturbation_aware_mhat
from ..explain.run import explain_all, needed_mhats
from ..models.hmodels import fit_mhat
from .ranking import stable


def randomized_copy(bb, seed):
    bb_r = copy.copy(bb)
    if bb.torch_model is not None:
        m = detached_copy(bb.torch_model)
        g = torch.Generator().manual_seed(seed + 4242)
        with torch.no_grad():
            for p in m.net.parameters():
                sd = float(p.std()) if p.numel() > 1 else 1.0
                if not (np.isfinite(sd) and sd > 0):
                    sd = 0.1
                p.copy_((torch.randn(p.shape, generator=g) * sd).to(p.device))
        bb_r.torch_model = m
    else:
        rng = np.random.default_rng(seed + 4242)
        clf = copy.deepcopy(bb.clf)
        clf.coef_ = rng.permutation(clf.coef_.ravel()).reshape(clf.coef_.shape)
        bb_r.clf = clf
    return bb_r


def methods_for(cfg, key, imps_ab):
    rc = cfg.get(key) or {}
    return [m for m in rc.get("methods", []) if m in imps_ab]


def no_sensitivity(cfg):
    out = dict(cfg)
    out["sensitivity"] = {}
    return out


def randomization_check(cfg, bb, H, tier, P, T, C, pairs, imps_ab, seed):
    methods = methods_for(cfg, "randomization", imps_ab)
    if not methods or len(pairs) == 0:
        return None
    n = min(int(cfg["randomization"]["n_pairs"]), len(pairs))
    sub = pairs[:n]
    bb_r = randomized_copy(bb, seed)
    mhat_r, _ = fit_mhat(H[C], bb_r.s(P[C], T[C]), seed)
    mhats = {"base": mhat_r}
    if "pam" in needed_mhats(cfg, methods):
        mhats["pam"], _ = perturbation_aware_mhat(bb_r, tier, P, T, C, cfg["J"], cfg["L"], cfg["mhat_aug_n"])
    imps_r, _, _, _ = explain_all(no_sensitivity(cfg), bb_r, mhats, tier, P, T, sub, methods, C)
    out = {}
    for m in methods:
        A = stable(np.abs(imps_ab[m][:n]))
        B = stable(np.abs(imps_r[m][:n]))
        rho = []
        for a, b in zip(A, B):
            if np.std(a) > 0:
                rho.append(spearmanr(a, b)[0] if np.std(b) > 0 else 0.0)
        out[m] = {"spearman_abs": float(np.nanmean(rho)) if rho else float("nan"),
                  "top1_same": float(np.mean(np.argmax(A, 1) == np.argmax(B, 1))), "n": int(n),
                  "frac_constant_after": float(np.mean([np.std(b) == 0 for b in B]))}
    return out


def robustness_check(cfg, bb, mhats, tier, P, T, C, pairs, imps_ab, seed):
    methods = methods_for(cfg, "robustness", imps_ab)
    if not methods or len(pairs) == 0:
        return None
    rc = cfg["robustness"]
    n = min(int(rc["n_pairs"]), len(pairs))
    sub = pairs[:n]
    a = sub[:, 0]
    rng = np.random.default_rng(seed + 5151)
    P2 = P.copy()
    rms = np.sqrt(((P[a] - P[a].mean(1, keepdims=True)) ** 2).sum(-1).mean(1))
    P2[a] = (P[a] + rc["noise"] * rms[:, None, None] * rng.standard_normal(P[a].shape)).astype(P.dtype)
    same_class = (bb.s(P[a], T[a]) > 0) == (bb.s(P2[a], T[a]) > 0)
    imps2, _, _, _ = explain_all(no_sensitivity(cfg), bb, mhats, tier, P2, T, sub, methods, C)
    out = {}
    for m in methods:
        A = stable(imps_ab[m][:n])
        B = stable(imps2[m][:n])
        rho = []
        for x, y, keep in zip(A, B, same_class):
            if keep and np.std(x) > 0 and np.std(y) > 0:
                rho.append(spearmanr(x, y)[0])
        top_same = np.argmax(np.abs(A), 1) == np.argmax(np.abs(B), 1)
        out[m] = {"spearman": float(np.nanmean(rho)) if rho else float("nan"),
                  "top1_same": float(np.mean(top_same[same_class])) if same_class.any() else float("nan"),
                  "n": int(same_class.sum())}
    return out


def complexity_entropy(M):
    A = np.abs(np.asarray(M, float))
    total = A.sum(1)
    ok = total > 0
    if not ok.any():
        return float("nan")
    p = A[ok] / total[ok, None]
    H = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)).sum(1) / np.log(A.shape[1])
    return float(H.mean())
