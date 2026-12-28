import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ..config import GT_DATASETS
from ..evaluation.stats import holm

PRIMARY = "ours_lite_sg"


def load_runs(dirs):
    runs = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "runs", "*", "*", "seed*", "result.json"))):
            try:
                with open(f, encoding="utf-8") as fh:
                    r = json.load(fh)
            except (ValueError, UnicodeDecodeError):
                continue
            r["_dir"] = os.path.dirname(f)
            runs.append(r)
    return runs


def passes_gate(r):
    return bool((r.get("reliance") or {}).get("uses_new"))


def frame(runs):
    rows = []
    for r in runs:
        fid = r.get("fidelity_suite") or {}
        loc = r.get("localization") or {}
        base = {"dataset": r["dataset"], "blackbox": r["blackbox"], "seed": r["seed"], "gate": passes_gate(r)}
        for m in set(fid) | set(loc):
            if m.startswith("_"):
                continue
            row = dict(base, method=m)
            for src in (loc.get("_meta", {}), fid.get("_oracle", {})):
                for k, v in src.items():
                    if isinstance(v, (int, float)):
                        row["_" + k] = v
            for src in (fid.get(m, {}), loc.get(m, {})):
                for k, v in src.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        row[k] = v
            calls = (r.get("calls_per_traj") or {}).get(m)
            if calls is not None:
                row["calls"] = calls
            rows.append(row)
    return pd.DataFrame(rows)


CONCEPT_COLS = ("dB_drop", "A_drop", "dB_closed", "GE", "teach_gain_f", "label_gain_y")


def concept_frame(runs, min_delta_B=0.01, min_A=0.55):
    rows = []
    for r in runs:
        loop = r.get("concept_loop") or {}
        usable = {"dB_drop": (loop.get("deltaB_Q") or 0) > min_delta_B, "A_drop": (loop.get("A_Q") or 0) >= min_A}
        for m, v in (loop.get("methods") or {}).items():
            row = {"dataset": r["dataset"], "blackbox": r["blackbox"], "seed": r["seed"], "gate": passes_gate(r),
                   "method": m, "deltaB_Q": loop.get("deltaB_Q"), "A_Q": loop.get("A_Q")}
            for k in CONCEPT_COLS:
                x = v.get(k)
                if x is not None and np.isfinite(x) and usable.get(k, True):
                    row[k] = x
            rows.append(row)
    return pd.DataFrame(rows)


def subset(F, ds, gated):
    s = F[F["dataset"] == ds]
    if gated and ds in GT_DATASETS:
        s = s[s["gate"]]
    return s


def values(F, ds, m, col, gated):
    s = subset(F, ds, gated)
    s = s[s["method"] == m]
    if col not in s:
        return np.array([])
    return s[col].dropna().values


def mean_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), 0
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return float(x.mean()), sd, len(x)


def paired(F, ds, col, a, b, gated):
    s = subset(F, ds, gated)
    if col not in s:
        return np.array([]), np.array([])
    A = s[s["method"] == a].set_index(["blackbox", "seed"])[col]
    B = s[s["method"] == b].set_index(["blackbox", "seed"])[col]
    j = pd.concat([A, B], axis=1, keys=["a", "b"]).dropna()
    return j["a"].values, j["b"].values


def compare_to_primary(F, ds, col, direction, methods, gated):
    names, ps, means = [], [], []
    for m in methods:
        if m == PRIMARY:
            continue
        a, b = paired(F, ds, col, PRIMARY, m, gated)
        if len(a) < 5:
            continue
        d = direction * (a - b)
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        names.append(m)
        ps.append(p)
        means.append(float(d.mean()))
    out = {}
    if ps:
        for m, pa, dm in zip(names, holm(ps), means):
            if pa < 0.05 and dm > 0:
                out[m] = "better"
            elif pa < 0.05 and dm < 0:
                out[m] = "worse"
            else:
                out[m] = "ns"
    return out


def faithful_set(F, ds, methods):
    s = F[F["dataset"] == ds]
    names, ps = [], []
    for m in methods:
        x = s[s["method"] == m]["AOPC_comp_norm"].dropna().values if "AOPC_comp_norm" in s else []
        if len(x) < 5:
            continue
        p = 1.0 if np.allclose(x, 0) else float(wilcoxon(x, alternative="greater").pvalue)
        names.append(m)
        ps.append(p)
    if not ps:
        return set()
    return {m for m, pa in zip(names, holm(ps)) if pa < 0.05}


def cell_ranks(F, ds, col, direction, methods, gated):
    s = subset(F, ds, gated)
    s = s[s["method"].isin(methods)]
    if col not in s or s.empty:
        return {}
    wide = s.pivot_table(index=["blackbox", "seed"], columns="method", values=col)
    wide = wide.reindex(columns=methods).dropna()
    if wide.empty:
        return {}
    mean = wide.mean()
    rank = (-direction * mean).rank(method="average")
    return rank.to_dict()


def average_ranks(F, cells, methods, gated):
    ranks = {m: [] for m in methods}
    wins = {m: 0 for m in methods}
    used = 0
    for ds, col, direction in cells:
        rk = cell_ranks(F, ds, col, direction, methods, gated)
        if not rk:
            continue
        used += 1
        for m in methods:
            ranks[m].append(rk[m])
            if rk[m] == 1.0:
                wins[m] += 1
    out = {}
    for m in methods:
        if ranks[m]:
            out[m] = (float(np.mean(ranks[m])), wins[m], used)
    return out
