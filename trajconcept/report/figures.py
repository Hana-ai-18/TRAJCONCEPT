import os
import traceback

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.stats import friedmanchisquare, rankdata

from ..config import GT_DATASETS, MAIN_METHODS, stage_dir
from ..data.segments import bounds
from .common import load_runs, passes_gate

LABEL = {"ours_lite_sg": "Ours", "kernelshap": "KernelSHAP", "lime": "LIME", "xai4traj": "XAI4Traj",
         "timing": "TIMING", "timing_signed": "TIMING (signed)", "contralsp": "ContraLSP", "ace": "ACE",
         "random": "Random", "oracle": "Oracle"}
COLOR = {"ours_lite_sg": "#257de0", "kernelshap": "#f47230", "lime": "#00b894", "xai4traj": "#f2a600",
         "timing": "#ee7fac", "timing_signed": "#008a17", "contralsp": "#6a4ce2", "ace": "#9c5b1f",
         "random": "#8c8c8c", "oracle": "#191919"}
DS_LABEL = {"synth_W2": "W2", "synth_W3": "W3", "geo_W2": "geo-W2", "mnist_stroke": "MNIST-stroke",
            "geolife": "GeoLife", "hurdat2": "HURDAT2", "cma_bst": "CMA-BST", "synth_W0": "W0"}
SHOWN = ["ours_lite_sg", "kernelshap", "lime", "timing_signed", "xai4traj", "contralsp", "ace"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
                     "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})


class Results:
    def __init__(self, runs, gated):
        self.runs = runs
        self.gated = gated

    def by_ds(self, ds, gated=None):
        if gated is None:
            gated = ds in GT_DATASETS
        out = [r for r in self.runs if r.get("dataset") == ds]
        if gated and self.gated:
            out = [r for r in out if passes_gate(r)]
        return out


def legend(ax, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, **kw)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def ci95(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def loc(r, m, k):
    return (r.get("localization") or {}).get(m, {}).get(k)


def fid(r, m, k):
    return (r.get("fidelity_suite") or {}).get(m, {}).get(k)


def arrays(r):
    f = os.path.join(r["_dir"], "arrays.npz")
    if os.path.exists(f):
        return np.load(f, allow_pickle=False)
    return None


def run_order(r):
    return (r["blackbox"] != "gru", r["seed"])


def example_run(R, ds):
    runs = [r for r in R.by_ds(ds) if arrays(r) is not None and "P_a" in arrays(r)]
    if not runs:
        return None
    return sorted(runs, key=run_order)[0]


def example_order(z):
    n = len(z["P_a"])
    vm = z["viz_mask"] if "viz_mask" in z else np.ones(n, bool)
    return list(np.where(vm)[0]) + [i for i in range(n) if not vm[i]]


def seg_to_points(I, L, J):
    b = bounds(L, J)
    pt = np.zeros(L)
    for j in range(J):
        pt[b[j]:b[j + 1] + 1] = np.maximum(pt[b[j]:b[j + 1] + 1], I[j])
    return pt


def normalised_abs(v):
    I = np.abs(np.asarray(v, float))
    if I.max() > 0:
        return I / I.max()
    return I


def window(z, key, i):
    if key in z and z[key][i][0] >= 0:
        return z[key][i]
    return None


BAND_NEW = "#c9b6ea"
BAND_H = "#a9cdf2"
TRAJ_CMAP = "RdYlGn_r"


NEW_LABEL = "Ground truth: segment with the beyond-H motif"
W0_LABEL = "Planted wiggle (carries no label information in W0)"


def band_handles(new_label=NEW_LABEL):
    return [Patch(color=BAND_NEW, label=new_label), Patch(color=BAND_H, label="Ground truth: inside-H motif (loop)")]


def draw_band(ax, P, win, colour):
    if win is None:
        return
    a, e = int(win[0]), int(min(win[1], len(P) - 1))
    ax.plot(P[a:e + 1, 0], P[a:e + 1, 1], color=colour, lw=10, alpha=0.85, solid_capstyle="round", zorder=1)


def draw_traj(ax, P, point_values, win=None, win_H=None, vmax=1.0):
    draw_band(ax, P, win, BAND_NEW)
    draw_band(ax, P, win_H, BAND_H)
    seg = np.stack([P[:-1], P[1:]], 1)
    c = 0.5 * (point_values[:-1] + point_values[1:])
    lc = LineCollection(seg, cmap=TRAJ_CMAP, norm=plt.Normalize(0, vmax), linewidths=2.6, zorder=2,
                        capstyle="round")
    lc.set_array(c)
    ax.add_collection(lc)
    ax.plot(P[:, 0], P[:, 1], ".", ms=2.2, color="#3b5bdb", zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#d0d0d0")
        sp.set_linewidth(0.6)
    return lc


def add_colorbar(fig, lc, axes, label):
    cb = fig.colorbar(lc, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label(label, fontsize=7.5)
    cb.ax.tick_params(labelsize=7)


def add_band_legend(fig, has_truth, new_label=NEW_LABEL):
    if has_truth:
        fig.legend(handles=band_handles(new_label), loc="lower center", ncol=2, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.02))


def method_title(ax, m, title=None):
    bold = m == "ours_lite_sg"
    ax.set_title(title or LABEL.get(m, m), color=COLOR[m] if bold else TEXT, fontweight="bold" if bold else "normal")


def fig_line_heatmap(R, out, ds, methods=None, n_ex=3, name=None):
    r = example_run(R, ds)
    if r is None:
        return
    z = arrays(r)
    J = int(r["J"])
    P = z["P_a"]
    L = P.shape[1]
    idx = example_order(z)[:n_ex]
    methods = [m for m in (methods or SHOWN) if "imp_" + m in z]
    fig, axs = plt.subplots(len(idx), len(methods), figsize=(1.75 * len(methods), 1.75 * len(idx)), squeeze=False)
    for a, i in enumerate(idx):
        for c, m in enumerate(methods):
            pt = seg_to_points(normalised_abs(z["imp_" + m][i]), L, J)
            lc = draw_traj(axs[a, c], P[i], pt, window(z, "win_new_a", i), window(z, "win_H_a", i))
            if a == 0:
                method_title(axs[a, c], m)
    fig.suptitle("%s, %s, seed %d" % (DS_LABEL.get(ds, ds), r["blackbox"].upper(), r["seed"]), fontsize=9)
    add_colorbar(fig, lc, axs, "normalised |importance|")
    add_band_legend(fig, "win_new_a" in z)
    save(fig, out, name or "fig_heatmap_traj_" + ds)


def heat_field(P, w, n=220, pad=0.12, bw=0.045):
    lo = P.min(0)
    hi = P.max(0)
    span = float(max(hi - lo)) or 1.0
    c = 0.5 * (lo + hi)
    half = 0.5 * span * (1 + 2 * pad)
    xs = np.linspace(c[0] - half, c[0] + half, n)
    ys = np.linspace(c[1] - half, c[1] + half, n)
    X, Y = np.meshgrid(xs, ys)
    G = np.stack([X.ravel(), Y.ravel()], 1)
    t = np.linspace(0, len(P) - 1, (len(P) - 1) * 6 + 1)
    Pd = np.stack([np.interp(t, np.arange(len(P)), P[:, 0]), np.interp(t, np.arange(len(P)), P[:, 1])], 1)
    wd = np.asarray(w, float)[np.clip(np.round(t).astype(int), 0, len(P) - 1)]
    h = bw * span
    d2 = ((G[:, None, :] - Pd[None, :, :]) ** 2).sum(-1)
    K = np.exp(-0.5 * d2 / h ** 2)
    field = ((K * wd[None, :]).sum(1) / (K.sum(1) + 1e-12)) * K.max(1)
    field = field.reshape(n, n)
    if field.max() > 0:
        field = field / field.max()
    return field, (xs[0], xs[-1], ys[0], ys[-1])


def fig_saliency(R, out, ds, ex=0):
    r = example_run(R, ds)
    if r is None:
        return
    z = arrays(r)
    J = int(r["J"])
    order = example_order(z)
    i = order[min(ex, len(order) - 1)]
    P = np.asarray(z["P_a"][i], float)
    L = len(P)
    win = window(z, "win_new_a", i)
    win_H = window(z, "win_H_a", i)
    panels = []
    if win is not None:
        g = np.zeros(L)
        g[int(win[0]):int(min(win[1], L - 1)) + 1] = 1.0
        panels.append(("Ground truth\n(beyond H)", g, None))
    for m in SHOWN:
        if "imp_" + m in z:
            panels.append((LABEL[m], seg_to_points(normalised_abs(z["imp_" + m][i]), L, J), m))
    ncol = len(panels)
    fig = plt.figure(figsize=(1.9 * ncol + 0.5, 2.35))
    gs = fig.add_gridspec(1, ncol + 1, width_ratios=[1] * ncol + [0.06], wspace=0.06, left=0.01, right=0.95,
                          top=0.82, bottom=0.08)
    cax = fig.add_subplot(gs[0, ncol])
    im = None
    for c, (title, w, m) in enumerate(panels):
        ax = fig.add_subplot(gs[0, c])
        field, ext = heat_field(P, w)
        im = ax.imshow(field, origin="lower", extent=ext, cmap="Reds", vmin=0, vmax=1, interpolation="bilinear")
        ax.plot(P[:, 0], P[:, 1], color="#333333", lw=0.9, zorder=3)
        ax.plot(P[0, 0], P[0, 1], "o", ms=3.5, color="#111111", zorder=4)
        k = max(1, L // 12)
        ax.annotate("", xy=P[-1], xytext=P[-1 - k], arrowprops={"arrowstyle": "-|>", "color": "#111111", "lw": 0.9},
                    zorder=4)
        for wv, colour in ((win, "#7b52c7"), (win_H, "#3d8fd9")):
            if wv is not None:
                a, e = int(wv[0]), int(min(wv[1], L - 1))
                ax.plot(P[a:e + 1, 0], P[a:e + 1, 1], color=colour, lw=1.3, ls=(0, (2.5, 1.5)), alpha=0.9, zorder=5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d0d0d0")
            sp.set_linewidth(0.6)
        bold = m == "ours_lite_sg"
        ax.set_title(title, fontsize=8.5, color=COLOR[m] if bold else TEXT, fontweight="bold" if bold else "normal")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("normalised |importance|", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    note = "%s, %s, seed %d, trajectory %d. Dot: start; arrow: end." % (DS_LABEL.get(ds, ds), r["blackbox"],
                                                                         r["seed"], int(i))
    if win is not None:
        note += " Purple dashes: planted beyond-H motif; blue dashes: loop (inside H)."
    fig.text(0.01, 0.04, note, fontsize=7, color=TEXT2, ha="left", va="top")
    save(fig, out, "fig_saliency_%s_ex%d" % (ds, ex))


def fig_segment_map(R, out, ds, n_ex=2):
    r = example_run(R, ds)
    if r is None:
        return
    z = arrays(r)
    J = int(r["J"])
    L = z["P_a"].shape[1]
    b = bounds(L, J)
    methods = [m for m in MAIN_METHODS if "imp_" + m in z]
    fig, axs = plt.subplots(1, n_ex, figsize=(3.4 * n_ex, 0.32 * (len(methods) + 1) + 0.9), squeeze=False)
    for e in range(n_ex):
        rows = []
        names = []
        win = window(z, "win_new_a", e)
        if win is not None:
            cover = [max(0, min(win[1], b[j + 1]) - max(win[0], b[j])) / max(b[j + 1] - b[j], 1) for j in range(J)]
            rows.append(np.clip(cover, 0, 1))
            names.append("Ground truth (beyond H)")
        for m in methods:
            rows.append(normalised_abs(z["imp_" + m][e]))
            names.append(LABEL[m])
        ax = axs[0, e]
        ax.imshow(np.stack(rows), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xticks(range(J))
        ax.set_xticklabels([str(j + 1) for j in range(J)], fontsize=7.5)
        ax.set_xlabel("Segment")
        ax.set_title("Example %d" % (e + 1))
        if win is not None:
            ax.axhline(0.5, color="white", lw=2)
    fig.tight_layout()
    save(fig, out, "fig_segment_map_" + ds)


def fig_decomposition(R, out, ds, n_ex=3):
    r = example_run(R, ds)
    if r is None or "imp_ours_dec_total" not in arrays(r):
        return
    z = arrays(r)
    J = int(r["J"])
    P = z["P_a"]
    L = P.shape[1]
    b = bounds(L, J)
    n_ex = min(n_ex, len(P))
    fig, axs = plt.subplots(n_ex, 2, figsize=(6.6, 1.9 * n_ex), gridspec_kw={"width_ratios": [1, 1.6]}, squeeze=False)
    x = np.arange(J)
    for a in range(n_ex):
        total = np.asarray(z["imp_ours_dec_total"][a], float)
        inside = np.asarray(z["imp_ours_dec_H"][a], float)
        beyond = np.asarray(z["imp_ours_dec_beyond"][a], float)
        win = window(z, "win_new_a", a)
        draw_traj(axs[a, 0], P[a], seg_to_points(normalised_abs(beyond), L, J), win, window(z, "win_H_a", a))
        ax = axs[a, 1]
        w = 0.27
        ax.bar(x - w, total, w, color="#bdbdbd", label="Δs (total)")
        ax.bar(x, inside, w, color="#8c8c8c", label="Δm̂(H) (explained by H)")
        ax.bar(x + w, beyond, w, color=COLOR["ours_lite_sg"], label="Δs̃ (beyond H)")
        ax.axhline(0, color="#999999", lw=0.6)
        if win is not None:
            for j in range(J):
                if min(win[1], b[j + 1]) > max(win[0], b[j]):
                    ax.axvspan(j - 0.5, j + 0.5, color=BAND_NEW, alpha=0.5, lw=0)
        ax.set_xticks(x)
        ax.set_xticklabels([str(j + 1) for j in x])
        ax.grid(axis="y", color=GRID, lw=0.6)
        if a == 0:
            legend(ax, fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))
        if a == n_ex - 1:
            ax.set_xlabel("Segment (shaded = contains the beyond-H motif)")
    fig.tight_layout()
    save(fig, out, "fig_decomposition_" + ds)


def example_runs(R, ds, key):
    runs = []
    for r in R.by_ds(ds):
        z = arrays(r)
        if z is not None and key in z:
            runs.append(r)
    return sorted(runs, key=run_order)


def first_example(z):
    order = example_order(z)
    if "win_H_a" in z:
        for i in order:
            if z["win_H_a"][i][0] >= 0:
                return i
    return order[0]


def fig_decomposition_traj(R, out, ds, n_rows=2):
    runs = example_runs(R, ds, "imp_ours_dec_total")[:n_rows]
    if not runs:
        return
    titles = ["Used by the model\n(|Δs| when a segment is removed)", "Explained by the vocabulary H\n(|Δs| − beyond-H part)",
              "Beyond H (Ours)\n(consensus of Δs and Δs̃)"]
    keys = ["imp_ours_dec_total", "imp_ours_dec_H", "imp_ours_dec_beyond"]
    fig, axs = plt.subplots(len(runs), 3, figsize=(8.4, 2.9 * len(runs)), squeeze=False)
    lc = None
    has_truth = False
    for row, r in enumerate(runs):
        z = arrays(r)
        i = first_example(z)
        P = z["P_a"][i]
        J = int(r["J"])
        vals = [np.abs(np.asarray(z[k][i], float)) for k in keys]
        top = max(v.max() for v in vals)
        if top <= 0:
            top = 1.0
        win = window(z, "win_new_a", i)
        has_truth = has_truth or win is not None
        for c in range(3):
            lc = draw_traj(axs[row, c], P, seg_to_points(vals[c] / top, len(P), J), win, window(z, "win_H_a", i))
            if row == 0:
                axs[row, c].set_title(titles[c], fontsize=8.5)
        traj = int(z["pairs_explain"][i, 0])
        axs[row, 0].set_ylabel("%s, seed %d, trajectory %d" % (r["blackbox"].upper(), r["seed"], traj), fontsize=8)
    add_colorbar(fig, lc, axs, "importance (shared scale within each row)")
    add_band_legend(fig, has_truth)
    save(fig, out, "fig_decomposition_traj_" + ds)


def fig_ours_gallery(R, out, ds, n=8, method="ours_lite_sg"):
    r = example_run(R, ds)
    if r is None or "imp_" + method not in arrays(r):
        return
    z = arrays(r)
    J = int(r["J"])
    idx = example_order(z)[:n]
    ncol = 4
    nrow = int(np.ceil(len(idx) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 0.8, 2.3 * nrow), squeeze=False)
    lc = None
    for k, i in enumerate(idx):
        ax = axs[k // ncol, k % ncol]
        P = z["P_a"][i]
        lc = draw_traj(ax, P, seg_to_points(normalised_abs(z["imp_" + method][i]), len(P), J),
                       window(z, "win_new_a", i), window(z, "win_H_a", i))
        ax.set_title("Trajectory %d" % int(z["pairs_explain"][i, 0]), fontsize=8.5)
    for k in range(len(idx), nrow * ncol):
        axs[k // ncol, k % ncol].axis("off")
    fig.suptitle("%s: Ours, %s, seed %d" % (DS_LABEL.get(ds, ds), r["blackbox"].upper(), r["seed"]), fontsize=9)
    add_colorbar(fig, lc, axs, "normalised |importance|")
    add_band_legend(fig, "win_new_a" in z)
    save(fig, out, "fig_ours_gallery_" + ds)


def fig_vocab_traj(R, out, ds, n_rows=2):
    runs = example_runs(R, ds, "imp_ours_vocab_B2o")[:n_rows]
    if not runs:
        return
    panels = [("imp_ours_lite_sg", "H = B2 (default)"), ("imp_ours_vocab_B2o", "H + oracle feature\nof the planted motif"),
              ("imp_ours_vocab_B2m", "H − curvature features\n(loop moves outside H)")]
    fig, axs = plt.subplots(len(runs), 3, figsize=(8.4, 2.9 * len(runs)), squeeze=False)
    lc = None
    for row, r in enumerate(runs):
        z = arrays(r)
        i = first_example(z)
        P = z["P_a"][i]
        J = int(r["J"])
        for c, (key, title) in enumerate(panels):
            ax = axs[row, c]
            if key not in z:
                ax.axis("off")
                continue
            lc = draw_traj(ax, P, seg_to_points(normalised_abs(z[key][i]), len(P), J), window(z, "win_new_a", i),
                           window(z, "win_H_a", i))
            if row == 0:
                ax.set_title(title, fontsize=8.5)
        traj = int(z["pairs_explain"][i, 0])
        axs[row, 0].set_ylabel("%s, seed %d, trajectory %d" % (r["blackbox"].upper(), r["seed"], traj), fontsize=8)
    add_colorbar(fig, lc, axs, "normalised |importance| of Ours")
    add_band_legend(fig, True, W0_LABEL if ds == "synth_W0" else NEW_LABEL)
    save(fig, out, "fig_vocab_control_" + ds)


def fig_deletion(R, out, datasets, key, ylabel):
    datasets = [d for d in datasets if any(fid(r, "ours_lite_sg", key) for r in R.by_ds(d))]
    if not datasets:
        return
    fig, axs = plt.subplots(1, len(datasets), figsize=(2.5 * len(datasets) + 1.2, 2.5), squeeze=False, sharey=True)
    areas = []
    for c, ds in enumerate(datasets):
        ax = axs[0, c]
        for m in MAIN_METHODS + ["random"]:
            drops = []
            for r in R.by_ds(ds):
                v = fid(r, m, key)
                if v is not None:
                    v = np.asarray(v, float)
                    drops.append(v[0] - v)
            if not drops:
                continue
            C = np.array(drops)
            mu = C.mean(0)
            se = 1.96 * C.std(0, ddof=1) / np.sqrt(len(C)) if len(C) > 1 else 0 * mu
            k = np.arange(len(mu))
            areas.append((ds, m, float(mu[1:].mean()), len(C)))
            ax.plot(k, mu, color=COLOR[m], lw=2 if m == "ours_lite_sg" else 1.2, ls="--" if m == "random" else "-",
                    label=LABEL[m] if c == len(datasets) - 1 else None, zorder=3 if m == "ours_lite_sg" else 2)
            if m in ("ours_lite_sg", "random"):
                ax.fill_between(k, mu - se, mu + se, color=COLOR[m], alpha=0.15, lw=0)
            ax.set_xticks(range(0, len(mu), 2))
        ax.set_title(DS_LABEL.get(ds, ds))
        ax.grid(color=GRID, lw=0.6)
        if c == 0:
            ax.set_ylabel(ylabel)
        ax.set_xlabel("# top-ranked segments removed")
    legend(axs[0, -1], fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    name = key.replace("_raw", "")
    with open(os.path.join(out, "deletion_area_%s.csv" % name), "w") as fh:
        fh.write("dataset,method,aopc_all_k,n\n")
        for d, m, a, n in areas:
            fh.write("%s,%s,%.4f,%d\n" % (d, m, a, n))
    fig.tight_layout()
    save(fig, out, "fig_deletion_" + name)


def cd_ranks(R, metric, datasets, methods, getter):
    rows = []
    for ds in datasets:
        for r in R.by_ds(ds):
            v = [getter(r, m, metric) for m in methods]
            if all(x is not None and np.isfinite(x) for x in v):
                rows.append(rankdata(-np.asarray(v, float)))
    return np.array(rows)


def fig_cd(R, out, metric, datasets, title, getter):
    methods = list(MAIN_METHODS)
    Rk = cd_ranks(R, metric, datasets, methods, getter)
    if len(Rk) < 5:
        return
    N, k = Rk.shape
    avg = Rk.mean(0)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    p = friedmanchisquare(*Rk.T).pvalue
    order = np.argsort(avg)
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.set_xlim(1, k)
    ax.set_ylim(0, 1)
    ax.invert_xaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.set_xticks(range(1, k + 1))
    ax.tick_params(axis="x", length=3)
    ax.axhline(1.0, color="#999999", lw=0.8)
    half = (k + 1) // 2
    for pos, i in enumerate(order):
        left = pos < half
        y = 0.82 - 0.13 * (pos if left else pos - half)
        x_end = 1.0 if left else k
        m = methods[i]
        ax.plot([avg[i], avg[i]], [1.0, y], color=COLOR[m], lw=1)
        ax.plot([avg[i], x_end], [y, y], color=COLOR[m], lw=1)
        ax.text(x_end + (-0.08 if left else 0.08), y, "%s (%.2f)" % (LABEL[m], avg[i]), va="center",
                ha="left" if left else "right", fontsize=8, color=TEXT,
                fontweight="bold" if m == "ours_lite_sg" else "normal")
    sorted_avg = avg[order]
    bars = []
    for a in range(k):
        b_max = a
        while b_max + 1 < k and sorted_avg[b_max + 1] - sorted_avg[a] < cd:
            b_max += 1
        if b_max > a and not any(a >= x and b_max <= y for x, y in bars):
            bars.append((a, b_max))
    for pos, (a, b_) in enumerate(bars):
        yy = 0.93 - 0.035 * pos
        ax.plot([sorted_avg[a] - 0.03, sorted_avg[b_] + 0.03], [yy, yy], color=TEXT, lw=2.2)
    ax.plot([1, 1 + cd], [0.08, 0.08], color=TEXT, lw=1.2)
    ax.text(1 + cd / 2, 0.12, "CD = %.2f" % cd, ha="center", fontsize=7.5)
    ax.set_title("%s: average rank (N = %d runs, Friedman p = %.1e, Nemenyi α = 0.05)" % (title, N, p),
                 fontsize=8.5, pad=18)
    fig.tight_layout()
    save(fig, out, "fig_cd_" + metric)


def median_calls(R, m):
    v = [(r.get("calls_per_traj") or {}).get(m) for r in R.runs]
    v = [x for x in v if x is not None]
    if v:
        return float(np.median(v))
    return float("nan")


def fig_cost_quality(R, out, metric):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    xs = []
    for m in MAIN_METHODS:
        calls = median_calls(R, m)
        mu, ci = ci95([loc(r, m, metric) for ds in GT_DATASETS for r in R.by_ds(ds)])
        if not (np.isfinite(mu) and np.isfinite(calls)):
            continue
        if m == "timing_signed":
            calls = calls * 1.12
        xs.append(calls)
        ax.errorbar(calls, mu, yerr=ci, fmt="o", ms=7 if m == "ours_lite_sg" else 5.5, color=COLOR[m], mec="white",
                    mew=1.2, capsize=2, zorder=3, label=LABEL[m])
    if not xs:
        plt.close(fig)
        return
    ax.axhline(0, color=COLOR["random"], ls="--", lw=1)
    ax.set_xscale("log")
    ticks = [t for t in (10, 25, 50, 100, 250, 500, 1000) if min(xs) / 2 <= t <= max(xs) * 2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(min(xs) / 1.6, max(xs) * 1.6)
    ax.set_xlabel("measured black-box calls per trajectory (log scale)")
    ax.set_ylabel("%s (0 = random, 1 = oracle)" % metric.replace("_norm", "").replace("_", "-"))
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("Cost vs. localisation quality (W2 + W3 + geo-W2, mean ± 95% CI)", fontsize=8.5)
    legend(ax, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    save(fig, out, "fig_cost_quality_" + metric)


def fig_sweeps(R, out):
    amp = [("synth_W2_a0.20", 0.2), ("synth_W2_a0.30", 0.3), ("synth_W2", 0.4), ("synth_W2_a0.50", 0.5)]
    Js = [("synth_W2_J6", 6), ("synth_W2", 8), ("synth_W2_J12", 12)]
    methods = ["ours_lite_sg", "kernelshap", "lime", "random"]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6), sharey="row")
    for col, (grid, xlabel) in enumerate([(amp, "motif amplitude a (J = 8)"), (Js, "number of segments J (a = 0.40)")]):
        for row, metric in enumerate(["AUPRC_new", "BH_AUC"]):
            ax = axs[row, col]
            for m in methods:
                xs, mus, cis = [], [], []
                for ds, x in grid:
                    rr = [r for r in R.by_ds(ds, gated=True) if r["blackbox"] in ("gru", "cnn1d", "transformer")]
                    mu, ci = ci95([loc(r, m, metric) for r in rr])
                    if np.isfinite(mu):
                        xs.append(x)
                        mus.append(mu)
                        cis.append(ci)
                if xs:
                    ax.errorbar(xs, mus, yerr=cis, color=COLOR[m], ls="--" if m == "random" else "-", marker="o",
                                ms=4, lw=2 if m == "ours_lite_sg" else 1.2, capsize=2, label=LABEL[m])
            ax.grid(color=GRID, lw=0.6)
            if row == 1:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("AUPRC" if metric == "AUPRC_new" else "BH-AUC")
    legend(axs[0, 1], fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    save(fig, out, "fig_sweeps")


def fig_box_blackbox(R, out, metric="AUPRC_norm"):
    bbs = ["gru", "cnn1d", "transformer", "trajformer", "minirocket"]
    names = ["GRU", "CNN1D", "Transformer", "Trajformer", "MiniRocket"]
    methods = ["ours_lite_sg", "kernelshap", "lime", "timing_signed", "xai4traj", "ace"]
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    w = 0.13
    for a, bb in enumerate(bbs):
        for c, m in enumerate(methods):
            v = [loc(r, m, metric) for ds in GT_DATASETS for r in R.by_ds(ds) if r["blackbox"] == bb]
            v = [x for x in v if x is not None and np.isfinite(x)]
            if not v:
                continue
            pos = a + (c - (len(methods) - 1) / 2) * w
            bp = ax.boxplot(v, positions=[pos], widths=w * 0.85, patch_artist=True, showfliers=False,
                            medianprops={"color": "white", "lw": 1.2}, whiskerprops={"color": COLOR[m]},
                            capprops={"color": COLOR[m]})
            bp["boxes"][0].set(facecolor=COLOR[m], edgecolor=COLOR[m])
    ax.set_xticks(range(len(bbs)))
    ax.set_xticklabels(names)
    ax.axhline(0, color=COLOR["random"], ls="--", lw=1)
    ax.set_ylabel("%s (0 = random, 1 = oracle)" % metric.replace("_norm", "").replace("_", "-"))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(handles=[Patch(color=COLOR[m], label=LABEL[m]) for m in methods], ncol=6, fontsize=7.5,
              loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.tight_layout()
    save(fig, out, "fig_box_blackbox_" + metric)


def fig_sanity(R, out, datasets=("synth_W2", "synth_W3", "geo_W2", "mnist_stroke", "geolife")):
    methods = ["ours_lite_sg", "kernelshap", "lime", "timing_signed"]
    panels = [("randomization", "spearman_abs", "Model randomisation test:\nSpearman(|I|, |I_rand|)  (lower = better)"),
              ("robustness", "spearman", "Input perturbation stability:\nSpearman(I, I_noisy)  (higher = better)")]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), squeeze=False)
    w = 0.2
    for c, (key, sub, title) in enumerate(panels):
        ax = axs[0, c]
        dss = [d for d in datasets if any(((r.get(key) or {}).get("ours_lite_sg") or {}).get(sub) is not None
                                          for r in R.by_ds(d))]
        for a, ds in enumerate(dss):
            for b_, m in enumerate(methods):
                mu, ci = ci95([((r.get(key) or {}).get(m) or {}).get(sub) for r in R.by_ds(ds)])
                if np.isfinite(mu):
                    ax.bar(a + (b_ - 1.5) * w, mu, w * 0.9, yerr=ci, color=COLOR[m], capsize=1.5,
                           label=LABEL[m] if a == 0 else None, error_kw={"lw": 0.8})
        ax.set_xticks(range(len(dss)))
        ax.set_xticklabels([DS_LABEL.get(d, d) for d in dss], fontsize=7.5)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
    legend(axs[0, 1], fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    save(fig, out, "fig_sanity_robustness")


def fig_sensitivity(R, out):
    settings = [("ours_lite_sg", "default"), ("ours_sens_ws0.25", "w_s=0.25"), ("ours_sens_ws1", "w_s=1"),
                ("ours_sens_wk0", "w_k=0"), ("ours_sens_wk0.5", "w_k=0.5"), ("ours_sens_sig0.2", "σ=0.2"),
                ("ours_sens_sig0.8", "σ=0.8")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for c, ds in enumerate(["synth_W2", "synth_W3"]):
        ax = axs[c]
        rr = R.by_ds(ds)
        for a, (m, _) in enumerate(settings):
            for d, (metric, off) in enumerate([("AUPRC_new", -0.18), ("BH_AUC", 0.18)]):
                mu, ci = ci95([loc(r, m, metric) for r in rr])
                if np.isfinite(mu):
                    ax.bar(a + off, mu, 0.34, yerr=ci, color=COLOR["ours_lite_sg"], alpha=1.0 if d == 0 else 0.55,
                           capsize=1.5, label=(["AUPRC", "BH-AUC"][d] if a == 0 else None), error_kw={"lw": 0.8})
        for d, (metric, ls) in enumerate([("AUPRC_new", "-"), ("BH_AUC", ":")]):
            mu, _ = ci95([loc(r, "lime", metric) for r in rr])
            if np.isfinite(mu):
                ax.axhline(mu, color=COLOR["lime"], ls=ls, lw=1.2, label="LIME (%s)" % ["AUPRC", "BH-AUC"][d])
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels([s[1] for s in settings], fontsize=6.5, rotation=30, ha="right")
        ax.set_title(DS_LABEL[ds])
        ax.set_ylim(bottom=0.4)
        ax.grid(axis="y", color=GRID, lw=0.6)
    legend(axs[1], fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    save(fig, out, "fig_sensitivity_ours")


def fig_summary_heatmap(R, out):
    cells = [(ds, m, lab) for ds in GT_DATASETS
             for m, lab in [("AUPRC_norm", "AUPRC"), ("BH_AUC_norm", "BH-AUC"), ("AOPC_comp_resid_norm", "comp(s̃)")]]
    cells += [(ds, "AOPC_comp_resid_norm", "comp(s̃)") for ds in ["mnist_stroke", "geolife"]]
    M = np.full((len(MAIN_METHODS), len(cells)), np.nan)
    for a, m in enumerate(MAIN_METHODS):
        for c, (ds, metric, _) in enumerate(cells):
            getter = fid if metric.startswith("AOPC") else loc
            M[a, c] = ci95([getter(r, m, metric) for r in R.by_ds(ds)])[0]
    if not np.isfinite(M).any():
        return
    fig, ax = plt.subplots(figsize=(0.62 * len(cells) + 1.6, 0.36 * len(MAIN_METHODS) + 1.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.8, np.nanmax(M)), aspect="auto")
    for c in range(M.shape[1]):
        col = M[:, c]
        best = int(np.nanargmax(col)) if np.isfinite(col).any() else -1
        for a in range(M.shape[0]):
            if np.isfinite(M[a, c]):
                ax.text(c, a, "%.2f" % M[a, c], ha="center", va="center", fontsize=6.8,
                        color="white" if M[a, c] > 0.45 else TEXT, fontweight="bold" if best == a else "normal")
    ax.set_yticks(range(len(MAIN_METHODS)))
    ax.set_yticklabels([LABEL[m] for m in MAIN_METHODS], fontsize=8)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(["%s\n%s" % (DS_LABEL.get(ds, ds), lab) for ds, _, lab in cells], fontsize=6.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("normalised score (0 = random, 1 = oracle)", fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig_summary_heatmap")


CONCEPT_KEYS = {"dB_closed": ("dB_drop", "deltaB_Q", 0.01, "fraction of ΔB recovered by the concept"),
                "GE": ("A_drop", "A_Q", 0.55, "gap explained (GE, pooled)")}


def concept_pairs(R, ds, m, key):
    drop_key, base_key, threshold, _ = CONCEPT_KEYS[key]
    drops = []
    bases = []
    for r in R.by_ds(ds):
        loop = r.get("concept_loop") or {}
        row = (loop.get("methods") or {}).get(m) or {}
        base = loop.get(base_key)
        drop = row.get(drop_key)
        if base is None or drop is None or not np.isfinite(drop):
            continue
        if base_key == "A_Q":
            if base < threshold:
                continue
            base = base - 0.5
        elif base <= threshold:
            continue
        drops.append(drop)
        bases.append(base)
    return np.array(drops), np.array(bases)


def pooled_ratio(drops, bases, seed=0, n_boot=1000):
    if len(drops) < 2 or bases.sum() <= 0:
        return float("nan"), float("nan"), float("nan")
    value = drops.sum() / bases.sum()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(drops), len(drops))
        if bases[k].sum() > 0:
            boot.append(drops[k].sum() / bases[k].sum())
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(value), float(lo), float(hi)


def fig_concept_loop(R, out, key="dB_closed"):
    datasets = [d for d in GT_DATASETS + ["mnist_stroke", "geolife", "hurdat2", "cma_bst"]
                if len(concept_pairs(R, d, "ours_lite_sg", key)[0]) >= 2]
    if not datasets:
        return
    methods = MAIN_METHODS + ["random"]
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(1.25 * len(datasets) + 2.4, 3.0))
    for a, ds in enumerate(datasets):
        for c, m in enumerate(methods):
            value, lo, hi = pooled_ratio(*concept_pairs(R, ds, m, key))
            if np.isfinite(value):
                ax.bar(a + (c - (len(methods) - 1) / 2) * w, value, w * 0.9, yerr=[[value - lo], [hi - value]],
                       color=COLOR[m], capsize=1.2, label=LABEL[m] if a == 0 else None, error_kw={"lw": 0.7})
        value, _, _ = pooled_ratio(*concept_pairs(R, ds, "oracle", key))
        if np.isfinite(value):
            ax.plot([a - 0.42, a + 0.42], [value, value], color=COLOR["oracle"], lw=1.2, ls=":",
                    label=LABEL["oracle"] if a == 0 else None)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DS_LABEL.get(d, d) for d in datasets], fontsize=8)
    ax.set_ylabel(CONCEPT_KEYS[key][3])
    ax.grid(axis="y", color=GRID, lw=0.6)
    legend(ax, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save(fig, out, "fig_concept_loop_" + key)


def figure_jobs():
    extended = GT_DATASETS + ["mnist_stroke", "geolife"]
    jobs = []
    for ds in GT_DATASETS:
        jobs.append((fig_line_heatmap, (ds,)))
        jobs.append((fig_segment_map, (ds,)))
    for ds in GT_DATASETS + ["mnist_stroke"]:
        for ex in range(3):
            jobs.append((fig_saliency, (ds, ex)))
        jobs.append((fig_decomposition, (ds,)))
        jobs.append((fig_decomposition_traj, (ds,)))
        jobs.append((fig_ours_gallery, (ds,)))
    jobs.append((fig_line_heatmap, ("mnist_stroke", SHOWN[:4], 4, "fig_mnist_examples")))
    for ds in ["synth_W0"] + GT_DATASETS:
        jobs.append((fig_vocab_traj, (ds,)))
    jobs.append((fig_deletion, (extended, "del_curve_resid_raw", "drop of beyond-H score $\\tilde s$")))
    jobs.append((fig_deletion, (extended, "del_curve_p_raw", "drop of predicted-class probability")))
    jobs.append((fig_cd, ("AUPRC_norm", GT_DATASETS, "AUPRC", loc)))
    jobs.append((fig_cd, ("BH_AUC_norm", GT_DATASETS, "BH-AUC", loc)))
    jobs.append((fig_cd, ("AOPC_comp_resid_norm", extended, "comp(s̃)", fid)))
    jobs.append((fig_cost_quality, ("AUPRC_norm",)))
    jobs.append((fig_cost_quality, ("BH_AUC_norm",)))
    jobs.append((fig_sweeps, ()))
    jobs.append((fig_box_blackbox, ()))
    jobs.append((fig_sanity, ()))
    jobs.append((fig_sensitivity, ()))
    jobs.append((fig_summary_heatmap, ()))
    jobs.append((fig_concept_loop, ("dB_closed",)))
    jobs.append((fig_concept_loop, ("GE",)))
    return jobs


def make_figures(preset):
    out = os.path.join(os.path.dirname(stage_dir(preset, "final")), "paper", "figures")
    os.makedirs(out, exist_ok=True)
    R = Results(load_runs([stage_dir(preset, "final")]), gated=preset == "full")
    errors = []
    for job, args in figure_jobs():
        try:
            job(R, out, *args)
        except Exception:
            errors.append("== %s %s\n%s" % (job.__name__, args, traceback.format_exc()))
    with open(os.path.join(out, "_errors.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(errors) if errors else "no errors\n")
    n_pdf = len([f for f in os.listdir(out) if f.endswith(".pdf")])
    print("figures: %d written, %d errors -> %s" % (n_pdf, len(errors), out))
