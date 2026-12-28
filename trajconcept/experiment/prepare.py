import datetime
import json
import logging
import os
import platform

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..config import config_hash
from ..data.loaders import load_dataset, make_binary
from ..data.synthetic import make_semi, make_world
from ..data.vocabulary import compute_H

log = logging.getLogger("trajconcept")


def versions():
    import importlib
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ("numpy", "scipy", "sklearn", "torch", "shap", "pactus", "numba"):
        try:
            out[p] = getattr(importlib.import_module(p), "__version__", "?")
        except Exception:
            out[p] = "missing"
    return out


def cv_auc(H, y):
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(clf, H, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def expected_pairs(H, z, sel, yb, n_pair, rng):
    frac = min(1.0, 0.30 * n_pair / len(sel))
    k1 = rng.permutation(np.where(yb)[0])[:max(1, int(round(frac * yb.sum())))]
    k0 = rng.permutation(np.where(~yb)[0])[:max(1, int(round(frac * (~yb).sum())))]
    Hs = H[sel]
    cor = []
    for q in range(Hs.shape[1]):
        if Hs[:, q].std() > 0:
            cor.append(abs(np.corrcoef(Hs[:, q], z)[0, 1]))
        else:
            cor.append(0)
    top6 = np.argsort(-np.nan_to_num(np.array(cor)))[:6]
    Z = np.column_stack([z, Hs[:, top6]])
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    S = np.abs(Z[k1][:, None, 0] - Z[k0][None, :, 0])
    D = np.sqrt(((Z[k1][:, None, :] - Z[k0][None, :, :]) ** 2).mean(-1))
    bad = (S > 0.2) | (D > 0.5)
    r, c = linear_sum_assignment(np.where(bad, 1e6 + D, D))
    return int(np.sum(~bad[r, c]))


def pick_pair(data, cfg):
    lab = data["label"]
    classes, counts = np.unique(lab, return_counts=True)
    ok = sorted(classes[counts >= 100])
    idx = np.where(np.isin(lab, ok))[0]
    rng = np.random.default_rng(cfg["subsample_seed"])
    if len(idx) > 20000:
        idx = np.sort(rng.choice(idx, 20000, replace=False))
    H, _ = compute_H(data["P"][idx], data["T"][idx], "B2")
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0)
    proba = cross_val_predict(clf, H, lab[idx], cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")
    col = {c: k for k, c in enumerate(sorted(np.unique(lab[idx])))}
    full_counts = dict(zip(classes, counts))
    table = []
    for i, a in enumerate(ok):
        for b in ok[i + 1:]:
            sel = np.where((lab[idx] == a) | (lab[idx] == b))[0]
            z = np.log(proba[sel, col[b]] + 1e-6) - np.log(proba[sel, col[a]] + 1e-6)
            yb = lab[idx][sel] == b
            n_pair = min(full_counts[a] + full_counts[b], cfg["max_n_real"])
            table.append({"pair": [str(a), str(b)], "expected_pairs": expected_pairs(H, z, sel, yb, n_pair, rng),
                          "n_pair_used": int(n_pair)})
    table.sort(key=lambda t: -t["expected_pairs"])
    return table[0], table[:5]


def select_real(cfg, prereg):
    keep = []
    threshold = int(np.ceil(cfg["include_factor"] * cfg["min_pairs"]))
    for name in cfg["real_candidates"]:
        try:
            best, top5 = pick_pair(load_dataset(name, cfg), cfg)
        except Exception as e:
            prereg["pairs"][name] = {"included": False, "reason": "load error: %r" % e}
            continue
        ok = best["expected_pairs"] >= threshold
        reason = "enough expected pairs" if ok else "expected pairs %d < %d" % (best["expected_pairs"], threshold)
        prereg["pairs"][name] = dict(best, top5=top5, included=bool(ok), reason=reason)
        if ok:
            keep.append(name)
    return keep


def attach_H(data, cache_dir):
    f = os.path.join(cache_dir, data["name"] + "_H.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        data["H"] = z["H"]
        data["H_names"] = [str(x) for x in z["names"]]
        return data
    H, names = compute_H(data["P"], data["T"], "B2")
    tmp = f + ".tmp%d.npz" % os.getpid()
    np.savez_compressed(tmp, H=H, names=np.array(names))
    os.replace(tmp, f)
    data["H"] = H
    data["H_names"] = names
    return data


def build_dataset(name, cfg, prereg, cache_dir):
    if name.startswith("synth_W2_a"):
        amp = float(name[len("synth_W2_a"):])
        cfg_amp = dict(cfg)
        cfg_amp["synth"] = dict(cfg["synth"], amp_new=amp)
        data = make_world(load_dataset(cfg["synthetic_base"], cfg), "synth_W2", cfg_amp, name=name)
        data["amp"] = amp
        data["sweep_kind"] = "amp"
    elif name.startswith("synth_W2_J"):
        data = make_world(load_dataset(cfg["synthetic_base"], cfg), "synth_W2", cfg, name=name)
        data["J"] = int(name[len("synth_W2_J"):])
        data["amp"] = cfg["synth"]["amp_new"]
        data["sweep_kind"] = "J"
    elif name.startswith("synth_"):
        data = make_world(load_dataset(cfg["synthetic_base"], cfg), name, cfg)
        data["amp"] = cfg["synth"]["amp_new"]
    elif name.startswith("geo_"):
        data = make_semi(load_dataset(cfg["semi_base"], cfg), "synth_" + name[len("geo_"):], cfg)
    else:
        pair = tuple(prereg["pairs"][name]["pair"])
        data = make_binary(load_dataset(name, cfg), pair, cfg["max_n_real"], cfg["subsample_seed"])
    return attach_H(data, cache_dir)


def sweep_config(cfg):
    out = dict(cfg)
    out["explainers"] = list(cfg["sweep_explainers"])
    out["sensitivity"] = {}
    out["randomization"] = {}
    out["robustness"] = {}
    out["curve_methods"] = []
    out["vocab_controls"] = []
    out["concept_loop"] = False
    return out


def config_for(data, cfg):
    if data.get("sweep_kind"):
        cfg = sweep_config(cfg)
    if "J" in data:
        cfg = dict(cfg, J=data["J"])
    return cfg


def task_list(cfg, prereg):
    tasks = []
    real = set(prereg.get("real_included", []))
    for name in cfg["run_datasets"]:
        if name in cfg["real_candidates"] and name not in real:
            continue
        for bb in cfg["blackboxes"]:
            for seed in cfg["seeds"]:
                tasks.append([name, bb, seed])
    sweeps = ["synth_W2_a%.2f" % a for a in cfg["amp_sweep"]] + ["synth_W2_J%d" % j for j in cfg["J_sweep"]]
    for name in sweeps:
        for bb in cfg["sweep_blackboxes"]:
            for seed in cfg["seeds"]:
                tasks.append([name, bb, seed])
    return tasks


def gates(cfg, prereg, cache_dir):
    base = load_dataset(cfg["synthetic_base"], cfg)
    gate = {}
    for w in cfg["synthetic_worlds"]:
        d = attach_H(make_world(base, w, cfg), cache_dir)
        gate[w] = {"AUC_gB_cv": cv_auc(d["H"], d["y"]),
                   "AUC_chir_from_H": cv_auc(d["H"], (np.asarray(d["chir"]) > 0).astype(int))}
    limit = cfg["invisible_auc_max"]
    if "synth_W1" in gate:
        gate["W1_invisible_to_H"] = bool(gate["synth_W1"]["AUC_gB_cv"] <= limit)
    for w in ("synth_W3", "synth_W4"):
        if w in gate:
            gate[w + "_invisible_to_H"] = bool(gate[w]["AUC_chir_from_H"] <= limit)
    prereg["synthetic_gate"] = gate
    semi = {}
    for w in cfg["semi_worlds"]:
        name = "geo_" + w.split("_")[1]
        d = build_dataset(name, cfg, prereg, cache_dir)
        semi[name] = {"AUC_chir_from_H": cv_auc(d["H"], (np.asarray(d["chir"]) > 0).astype(int)),
                      "n": int(len(d["y"])), "pos_rate": float(d["y"].mean())}
    prereg["semi_gate"] = semi


def prepare(cfg, out_dir):
    cache_dir = os.path.join(out_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(out_dir, "prereg.json")
    chash = config_hash(cfg)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            prereg = json.load(fh)
        if prereg["config_hash"] != chash:
            raise SystemExit("%s was created with another configuration (%s != %s); use a new results folder"
                             % (path, prereg["config_hash"], chash))
        return prereg
    prereg = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "config_hash": chash,
              "preset": cfg["preset"], "stage": cfg["stage"], "versions": versions(), "config": cfg, "pairs": {}}
    gates(cfg, prereg, cache_dir)
    needs_real = any(name in cfg["real_candidates"] for name in cfg["run_datasets"])
    prereg["real_included"] = select_real(cfg, prereg) if needs_real else []
    tasks = task_list(cfg, prereg)
    for name in sorted({t[0] for t in tasks}):
        build_dataset(name, cfg, prereg, cache_dir)
    prereg["tasks"] = tasks
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(prereg, fh, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)
    log.info("prepared %s: %d tasks", out_dir, len(tasks))
    return prereg


def load_prereg(out_dir):
    path = os.path.join(out_dir, "prereg.json")
    if not os.path.exists(path):
        raise SystemExit("not prepared: %s is missing" % path)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
