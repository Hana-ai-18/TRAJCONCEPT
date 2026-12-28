import time

import numpy as np

from .ace import ace
from .baselines import contralsp, kernelshap, lime_segments, timing, xai4traj
from .ours import explain_ours, main_key, ours_specs
from .scorer import Scorer

SEED = 777


def needed_mhats(cfg, methods):
    keys = {main_key(cfg["ours"])}
    for spec in ours_specs(cfg, methods).values():
        if spec[0] == "sg":
            keys.add(spec[3])
    keys.discard("base")
    return keys


def ace_variants(cfg, methods):
    out = {}
    for name in methods:
        if name == "ace":
            out[name] = (cfg["ace"]["n_concepts"], "local")
        elif name == "ace_global":
            out[name] = (cfg["ace"]["n_concepts"], "global")
        elif name.startswith("ace_k"):
            out[name] = (int(name[len("ace_k"):]), "local")
    return out


def explain_all(cfg, bb, mhats, tier, P, T, pairs, methods, donors):
    J = cfg["J"]
    L = cfg["L"]
    AB = np.concatenate([pairs[:, 0], pairs[:, 1]])
    n = len(AB)
    main_mhat = mhats[main_key(cfg["ours"])]
    scorer = Scorer(bb, main_mhat, tier)
    imps, cost, runtime, extra = explain_ours(cfg, scorer, mhats, P, T, AB, donors, methods)
    for name, fn, key in (("kernelshap", kernelshap, "shap_nsamples"), ("lime", lime_segments, "lime_nsamples")):
        want_resid = name + "_resid" in methods
        if name in methods or want_resid:
            c0 = scorer.calls
            t0 = time.time()
            M, M_resid = fn(scorer, P[AB], T[AB], J, L, cfg[key], SEED, with_resid=want_resid)
            runtime[name] = time.time() - t0
            if name in methods:
                imps[name] = M
                cost[name] = scorer.calls - c0
            if want_resid:
                imps[name + "_resid"] = M_resid
                cost[name + "_resid"] = scorer.calls - c0
        budget_name = name + "_resid_b27"
        if budget_name in methods:
            c0 = scorer.calls
            _, M_resid = fn(scorer, P[AB], T[AB], J, L, 27, SEED + 2, with_resid=True)
            imps[budget_name] = M_resid
            cost[budget_name] = scorer.calls - c0
        low_name = name + "_lowbudget"
        if low_name in methods:
            c0 = scorer.calls
            M, _ = fn(scorer, P[AB], T[AB], J, L, cfg["lowbudget_nsamples"], SEED + 1)
            imps[low_name] = M
            cost[low_name] = scorer.calls - c0
    if bb.differentiable and ("timing" in methods or "timing_signed" in methods):
        t0 = time.time()
        M_abs, M_signed = timing(bb, P[AB], T[AB], J, L, cfg["timing"], SEED)
        runtime["timing"] = time.time() - t0
        for name, M in (("timing", M_abs), ("timing_signed", M_signed)):
            if name in methods:
                imps[name] = M
                cost[name] = n * cfg["timing"]["n_samples"]
    for name in methods:
        if not bb.differentiable:
            break
        if name != "contralsp" and not name.startswith("contralsp_l"):
            continue
        ccfg = dict(cfg["contralsp"])
        if name != "contralsp":
            ccfg["lambda_1"] = float(name[len("contralsp_l"):])
        t0 = time.time()
        imps[name] = contralsp(bb, P[AB], T[AB], J, L, ccfg, SEED)
        runtime[name] = time.time() - t0
        cost[name] = n * ccfg["max_epochs"]
    variants = ace_variants(cfg, methods)
    if variants:
        t0 = time.time()
        M, c = ace(bb, scorer, P, T, AB, donors, J, L, cfg["ace"], SEED, variants)
        imps.update(M)
        cost.update(c)
        runtime.update({name: (time.time() - t0) / len(variants) for name in variants})
    if "xai4traj" in methods:
        c0 = scorer.calls
        t0 = time.time()
        M, status = xai4traj(scorer, P[AB], T[AB], J, L, cfg["xai4traj_sigma"], SEED)
        runtime["xai4traj"] = time.time() - t0
        imps["xai4traj"] = M
        cost["xai4traj"] = scorer.calls - c0
        extra["xai4traj_status"] = status
    return imps, cost, runtime, extra
