import json
import os
import time

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

from ..config import MAIN_METHODS
from ..evaluation import stats
from ..evaluation.concepts import concept_loop
from ..evaluation.detection import detect, invisibility_auc, reliance
from ..evaluation.faithfulness import DonorBank, fidelity_suite
from ..evaluation.localization import localization_suite
from ..evaluation.sanity import complexity_entropy, randomization_check, robustness_check
from ..explain.ours import perturbation_aware_mhat
from ..data.vocabulary import compute_H
from ..explain.run import explain_all, needed_mhats
from ..explain.scorer import Scorer
from ..models.blackbox import BlackBox
from ..models.hmodels import HClassifier, fit_leak_model, fit_mhat_variant, loglik_binary


def split_TCE(y, groups, seed, frac):
    sgk = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(y), int)
    for f, (_, te) in enumerate(sgk.split(np.zeros(len(y)), y, groups)):
        fold[te] = f
    nT = int(round(20 * frac["T"]))
    nC = int(round(20 * frac["C"]))
    T_idx = np.where(fold < nT)[0]
    C = np.where((fold >= nT) & (fold < nT + nC))[0]
    E = np.where(fold >= nT + nC)[0]
    k = max(2, int(round(1 / frac["val_in_T"])))
    sgk2 = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + 1)
    tr, va = next(sgk2.split(np.zeros(len(T_idx)), y[T_idx], groups[T_idx]))
    return T_idx[tr], T_idx[va], C, E


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def detection_step(data, s, split, cfg, seed):
    Ttr, Tval, C, E = split
    TC = np.concatenate([Ttr, C])
    y = data["y"]
    groups = data["groups"]
    H = data["H"]
    gB = HClassifier("hgb", seed).fit(H[TC], y[TC], H[Tval], y[Tval])
    gs = gB.s(H)
    ll = loglik_binary(s[E], y[E]) - loglik_binary(gs[E], y[E])
    dB, lo, hi, pB = stats.bootstrap_mean(ll, groups[E], cfg["bootstrap"], seed)
    pi = permutation_importance(gB.m, H[C], y[C], scoring="neg_log_loss", n_repeats=5, random_state=seed)
    top = np.argsort(-pi.importances_mean)[:cfg["match"]["topk"]]
    res = {"acc_gB": float(np.mean((gs[E] > 0) == y[E])), "deltaB": dB, "deltaB_lo": lo, "deltaB_hi": hi,
           "deltaB_p": pB, "L0": bool(lo > 0), "top_features": [data["H_names"][i] for i in top]}
    controls = {}
    for kind in ("hgb", "mlp", "knn"):
        controls[kind] = HClassifier(kind, seed).fit(H[Ttr], y[Ttr], H[Tval], y[Tval]).s(H)
    det, pe, dist, mhat = detect(s, H, y, groups, E, C, gs, top, cfg, seed, controls)
    res.update(det)
    if "chir" in data:
        res["invisibility_auc"] = invisibility_auc(H, data["chir"], TC, E, seed)
    return res, pe, dist, mhat, {"gs": gs, "top": top}


def pick_explained(pe, dist, cfg, seed):
    rng = np.random.default_rng(seed + 99)
    n_ex = min(cfg["n_explain"], len(pe))
    viz = np.argsort(dist)[:cfg["n_viz_pairs"]]
    rest = np.setdiff1d(np.arange(len(pe)), viz)
    pick = np.concatenate([viz, rng.choice(rest, size=max(0, n_ex - len(viz)), replace=False)])
    return pe[pick], len(viz)


def explanation_step(data, bb, s, mhat, context, pex, split, cfg, seed, res):
    Ttr, Tval, C, E = split
    P = data["P"]
    T = data["T"]
    H = data["H"]
    J = cfg["J"]
    L = cfg["L"]
    tier = cfg["tier"]
    methods = list(cfg["explainers"])
    mhats = {"base": mhat}
    variant_r2 = {}
    for key in sorted(needed_mhats(cfg, methods)):
        if key == "pam":
            mhats["pam"], res["mhat_aug_info"] = perturbation_aware_mhat(bb, tier, P, T, C, J, L, cfg["mhat_aug_n"])
        else:
            mhats[key], variant_r2[key] = fit_mhat_variant(H[C], s[C], seed, key)
    if variant_r2:
        res["mhat_variants_R2"] = variant_r2
    imps_ab, cost, runtime, extra = explain_all(cfg, bb, mhats, tier, P, T, pex, methods, C)
    n = len(pex)
    AB = np.concatenate([pex[:, 0], pex[:, 1]])
    eval_scorer = Scorer(bb, mhat, tier)
    bank = DonorBank(P, C, J, L)
    leak_model, res["leak_model_info"] = fit_leak_model(H, s, Ttr, C, seed)
    curve = [m for m in cfg["curve_methods"] if m in imps_ab]
    res["fidelity_suite"] = fidelity_suite(imps_ab, eval_scorer, P, T, AB, bank, J, L, cfg["fid"], seed + 7,
                                           leak_model, curve)
    res["n_explained"] = int(len(AB))
    res["cost_model_calls"] = cost
    res["calls_per_traj"] = {m: float(c) / len(AB) for m, c in cost.items()}
    res["runtime_sec"] = {m: float(v) / len(AB) for m, v in runtime.items()}
    res["complexity"] = {m: complexity_entropy(v) for m, v in imps_ab.items()}
    if "xai4traj_status" in extra:
        status = extra["xai4traj_status"]
        res["xai4traj_status"] = {k: status.count(k) for k in set(status)}
    if cfg.get("robustness"):
        res["robustness"] = robustness_check(cfg, bb, mhats, tier, P, T, C, pex, imps_ab, seed)
    if cfg.get("randomization"):
        res["randomization"] = randomization_check(cfg, bb, H, tier, P, T, C, pex, imps_ab, seed)
    imps_a = {m: v[:n] for m, v in imps_ab.items()}
    if "win_new" in data:
        res["localization"] = localization_suite(imps_a, data, pex[:, 0], J, L, seed + 11)
    arrays = {"P_a": P[pex[:, 0]], "P_b": P[pex[:, 1]], "T_a": T[pex[:, 0]], "s_a": s[pex[:, 0]],
              "s_b": s[pex[:, 1]], "pairs_explain": pex}
    for m, v in imps_ab.items():
        arrays["imp_" + m] = v[:n]
        arrays["imp_" + m + "_b"] = v[n:]
    for k in ("ours_dec_total", "ours_dec_H", "ours_dec_beyond"):
        if k in extra:
            arrays["imp_" + k] = extra[k][:n]
    if cfg.get("concept_loop"):
        res["concept_loop"] = concept_loop(cfg, data, s, split, context, pex, imps_ab, MAIN_METHODS, seed)
    if cfg.get("vocab_controls") and "win_new" in data:
        controls, control_arrays = vocabulary_controls(data, bb, s, split, cfg, seed, pex)
        res["vocab_control"] = controls
        arrays.update(control_arrays)
    for k in ("win_new", "win_H", "win_new2"):
        if k in data:
            arrays[k + "_a"] = data[k][pex[:, 0]]
            arrays[k + "_b"] = data[k][pex[:, 1]]
    return arrays


DETECTION_KEYS = ("L1", "A", "m", "delta", "p_delta", "mhat_R2", "acc_gB", "deltaB", "invisibility_auc")


def vocabulary_controls(data, bb, s, split, cfg, seed, pex):
    C = split[2]
    P = data["P"]
    T = data["T"]
    n = len(pex)
    cfg_v = dict(cfg, sensitivity={}, ours=dict(cfg["ours"], mhat_aug=False))
    out = {}
    arrays = {}
    for tier in cfg["vocab_controls"]:
        H, names = compute_H(P, T, tier)
        data_v = dict(data, H=H, H_names=names)
        det, _, _, mhat, _ = detection_step(data_v, s, split, cfg_v, seed)
        cfg_t = dict(cfg_v, tier=tier)
        imps, _, _, _ = explain_all(cfg_t, bb, {"base": mhat}, tier, P, T, pex, ["ours_lite_sg"], C)
        imp_a = imps["ours_lite_sg"][:n]
        loc = localization_suite({"ours_lite_sg": imp_a}, data, pex[:, 0], cfg["J"], cfg["L"], seed + 11)
        out[tier] = {"detection": {k: det[k] for k in DETECTION_KEYS if k in det},
                     "localization": loc["ours_lite_sg"], "random": loc["random"]}
        arrays["imp_ours_vocab_" + tier] = imp_a
    return out, arrays


def run_config(data, bb_kind, seed, cfg, outdir):
    t0 = time.time()
    os.makedirs(outdir, exist_ok=True)
    P = data["P"]
    T = data["T"]
    y = data["y"]
    split = split_TCE(y, data["groups"], seed, cfg["split"])
    Ttr, Tval, C, E = split
    bb = BlackBox(bb_kind, cfg, seed).fit(P[Ttr], T[Ttr], y[Ttr], P[Tval], T[Tval], y[Tval])
    s = bb.s(P, T)
    timing = {"blackbox": time.time() - t0}
    res = {"dataset": data["name"], "blackbox": bb_kind, "seed": seed, "pair": data.get("pair"), "n": int(len(y)),
           "n_T": int(len(Ttr) + len(Tval)), "n_C": int(len(C)), "n_E": int(len(E)), "bb_info": bb.info,
           "acc_f": float(np.mean((s[E] > 0) == y[E])), "tier": cfg["tier"], "J": cfg["J"],
           "amp": data.get("amp"), "sweep_kind": data.get("sweep_kind"), "stage": cfg.get("stage")}
    if "P_flip" in data:
        res["reliance"] = reliance(bb, data, s, E, T, cfg["reliance_gate"])
    t1 = time.time()
    res["detection"], pe, dist, mhat, context = detection_step(data, s, split, cfg, seed)
    timing["detection"] = time.time() - t1
    arrays = {"pairs_main": pe, "dist_main": dist}
    if len(pe) >= 3:
        t2 = time.time()
        pex, n_viz = pick_explained(pe, dist, cfg, seed)
        arrays.update(explanation_step(data, bb, s, mhat, context, pex, split, cfg, seed, res))
        arrays["viz_mask"] = np.arange(len(pex)) < n_viz
        timing["explain"] = time.time() - t2
    else:
        res["explain_note"] = "only %d matched pairs: explanation skipped" % len(pe)
    timing["total"] = time.time() - t0
    res["timing_sec"] = timing
    np.savez_compressed(os.path.join(outdir, "arrays.npz"), **arrays)
    tmp = os.path.join(outdir, "result.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=json_default)
    os.replace(tmp, os.path.join(outdir, "result.json"))
    return res
