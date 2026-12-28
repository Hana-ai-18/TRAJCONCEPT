import datetime
import json

import numpy as np
from scipy.stats import wilcoxon

from ..config import GT_DATASETS, base_config, selection_path, stage_dir
from ..report.common import load_runs


def candidate_score(r, method, metrics):
    loc = r.get("localization") or {}
    fid = r.get("fidelity_suite") or {}
    vals = []
    for k in metrics:
        src = fid if k.startswith("AOPC") else loc
        x = src.get(method, {}).get(k)
        if x is None or not np.isfinite(x):
            return None
        vals.append(x)
    return float(np.mean(vals))


def candidate_table(runs, dev):
    base = "ours_lite_sg"
    rows = []
    for c in dev["candidates"]:
        pairs = []
        per_ds = {ds: [] for ds in GT_DATASETS}
        for r in runs:
            a = candidate_score(r, c, dev["select_metrics"])
            b = candidate_score(r, base, dev["select_metrics"])
            if a is not None and b is not None:
                pairs.append((a, b))
                per_ds[r["dataset"]].append(a)
        if not pairs:
            rows.append({"cand": c, "n": 0})
            continue
        x, y = np.array(pairs).T
        d = x - y
        p = 1.0 if c == base or np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        rows.append({"cand": c, "n": int(len(x)), "score": float(x.mean()), "gain_vs_v18": float(d.mean()), "p": p,
                     "per_ds": {ds: float(np.mean(v)) if v else float("nan") for ds, v in per_ds.items()}})
    return rows


def contralsp_table(runs, cfg):
    default = cfg["contralsp"]["lambda_1"]
    table = {}
    for x in cfg["dev"]["contralsp_grid"]:
        name = "contralsp" if abs(x - default) < 1e-12 else "contralsp_l%g" % x
        vals = []
        for r in runs:
            v = (r.get("fidelity_suite") or {}).get(name, {}).get("AOPC_comp_norm")
            if v is not None and np.isfinite(v):
                vals.append(v)
        table[x] = {"method": name, "n": len(vals), "comp_p_norm": float(np.mean(vals)) if vals else float("nan")}
    return table


def ace_table(runs, cfg):
    default = cfg["ace"]["n_concepts"]
    table = {}
    for k in cfg["dev"]["ace_grid"]:
        name = "ace" if k == default else "ace_k%d" % k
        vals = []
        for r in runs:
            v = (r.get("fidelity_suite") or {}).get(name, {}).get("AOPC_comp_norm")
            if v is not None and np.isfinite(v):
                vals.append(v)
        table[k] = {"method": name, "n": len(vals), "comp_p_norm": float(np.mean(vals)) if vals else float("nan")}
    return table


def select(preset):
    cfg = base_config(preset)
    dev = cfg["dev"]
    runs = load_runs([stage_dir(preset, "dev")])
    gt = [r for r in runs if r.get("dataset") in GT_DATASETS and (r.get("reliance") or {}).get("uses_new")]
    if not gt and preset != "full":
        gt = [r for r in runs if r.get("dataset") in GT_DATASETS]
    if not gt:
        raise SystemExit("no development run passes gate R0")
    rows = candidate_table(gt, dev)
    valid = [r for r in rows if r.get("n")]
    best = max(valid, key=lambda r: r["score"])
    chosen = "ours_lite_sg"
    if best["cand"] != chosen and best["gain_vs_v18"] >= dev["select_min_gain"] and best["p"] < dev["select_alpha"]:
        chosen = best["cand"]
    lam = contralsp_table(runs, cfg)
    valid_lam = {k: v for k, v in lam.items() if v["n"]}
    lam_best = max(valid_lam, key=lambda k: valid_lam[k]["comp_p_norm"]) if valid_lam else None
    ace_t = ace_table(runs, cfg)
    valid_ace = {k: v for k, v in ace_t.items() if v["n"]}
    ace_best = max(valid_ace, key=lambda k: valid_ace[k]["comp_p_norm"]) if valid_ace else None
    sel = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "rule": dev, "table": rows,
           "ours": chosen, "params": dev["candidates"][chosen], "contralsp_table": lam,
           "contralsp_lambda_1": lam_best, "ace_table": ace_t, "ace_n_concepts": ace_best,
           "n_dev_configs_gate": len(gt), "n_dev_configs_all": len(runs)}
    with open(selection_path(preset), "w", encoding="utf-8") as fh:
        json.dump(sel, fh, indent=1, ensure_ascii=False, default=float)
    print("%d development runs pass gate R0" % len(gt))
    for r in valid:
        print("  %-16s score %.4f  gain %+.4f  p = %.3g  n = %d" % (r["cand"], r["score"], r["gain_vs_v18"], r["p"], r["n"]))
    print("chosen: %s %s" % (chosen, dev["candidates"][chosen]))
    print("ContraLSP lambda_1: %s" % lam_best)
    print("ACE concepts: %s" % ace_best)
    return sel
