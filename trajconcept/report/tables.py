import os

import numpy as np

from ..config import GT_DATASETS, MAIN_METHODS, REAL_DATASETS, base_config, stage_dir
from .common import PRIMARY, concept_frame, average_ranks, compare_to_primary, faithful_set, frame, load_runs, mean_std, values

LABEL = {
    "ours_lite_sg": "\\textbf{Ours}", "kernelshap": "KernelSHAP", "lime": "LIME", "xai4traj": "XAI4Traj",
    "timing": "TIMING", "timing_signed": "TIMING (signed)", "contralsp": "ContraLSP", "ace": "ACE (concept-based)",
    "ace_global": "ACE, global concept importance", "ace_k10": "ACE, 10 concepts", "ace_k25": "ACE, 25 concepts",
    "ace_k50": "ACE, 50 concepts",
    "random": "Random", "oracle": "Oracle (true motif window)",
    "ours_v18": "Ours (v18 setting)", "ours_lite_ck": "-- shifted grid",
    "ours_lite_sg_res": "-- consensus (\\(\\tilde s\\) only)", "ours_lite_sg_raw": "-- \\(\\hat m\\) (explain \\(s\\))",
    "ours_removal": "-- consensus \\& smoothing", "ours_noresid": "Occlusion on \\(s\\)",
    "kernelshap_resid": "KernelSHAP on \\(\\tilde s\\)", "lime_resid": "LIME on \\(\\tilde s\\)",
    "kernelshap_resid_b27": "KernelSHAP on \\(\\tilde s\\), 27 calls", "lime_resid_b27": "LIME on \\(\\tilde s\\), 27 calls",
    "kernelshap_lowbudget": "KernelSHAP, 27 calls", "lime_lowbudget": "LIME, 27 calls",
    "ours_lite_sgg": "Ours + greedy multi-segment deletion", "ours_sens_wk0": "-- sufficiency term ($w_k = 0$)",
    "ours_nosmooth": "-- \\(\\hat m\\) smoothing", "ours_mhat_ridge": "\\(\\hat m\\) = ridge regression",
    "ours_mhat_shallow": "\\(\\hat m\\) = shallow boosting (depth 2)", "ours_mhat_c25": "\\(\\hat m\\) fitted on 25\\% of C",
    "ours_mhat_c10": "\\(\\hat m\\) fitted on 10\\% of C",
}
DS_LABEL = {"synth_W2": "W2", "synth_W3": "W3", "geo_W2": "geo-W2", "mnist_stroke": "MNIST-stroke",
            "geolife": "GeoLife", "hurdat2": "HURDAT2", "cma_bst": "CMA-BST", "synth_W0": "W0", "synth_W4": "W4"}
GT_COLS = [("AUPRC_norm", 1), ("BH_AUC_norm", 1), ("AOPC_comp_resid_norm", 1)]


def fmt(m, s, d=3):
    return "%.*f $\\pm$ %.*f" % (d, m, d, s)


def rank_marks(vals, direction):
    v = {m: round(x, 3) for m, x in vals.items() if np.isfinite(x)}
    levels = sorted(set(v.values()), reverse=direction > 0)
    marks = {}
    for m, x in v.items():
        if x == levels[0]:
            marks[m] = "b"
        elif len(levels) > 1 and x == levels[1]:
            marks[m] = "u"
        else:
            marks[m] = ""
    return marks


def deco(txt, mark, star=False):
    if mark == "b":
        txt = "\\textbf{%s}" % txt
    elif mark == "u":
        txt = "\\underline{%s}" % txt
    if star:
        txt += "$^{*}$"
    return txt


def gray(txt):
    return "\\textcolor{gray}{%s}" % txt


def table_tex(caption, label, head, rows, colspec, notes=None, wide=True):
    env = "table*" if wide else "table"
    s = ["\\begin{%s}[t]" % env, "\\centering", "\\small", "\\caption{%s}" % caption, "\\label{%s}" % label,
         "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{%s}" % colspec, "\\toprule"]
    for h in head:
        s.append(h + " \\\\")
    s.append("\\midrule")
    for r in rows:
        if r == ["\\midrule"]:
            s.append("\\midrule")
            continue
        s.append(" & ".join(r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        s.append("\\par\\vspace{2pt}\\begin{minipage}{0.97\\linewidth}\\footnotesize %s\\end{minipage}" % notes)
    s.append("\\end{%s}" % env)
    return "\n".join(s) + "\n"


def two_level_head(first, datasets, sub):
    span = len(sub)
    top = "\\multirow{2}{*}{%s}" % first
    rules = ""
    for i, ds in enumerate(datasets):
        top += " & \\multicolumn{%d}{c}{%s}" % (span, DS_LABEL.get(ds, ds))
        rules += "\\cmidrule(lr){%d-%d}" % (2 + i * span, 1 + (i + 1) * span)
    return [top, rules + " & " + " & ".join(sub * len(datasets))]


def metric_block(F, datasets, metrics, methods, gated, add_random=True):
    cols = [(ds, c, d) for ds in datasets for c, d in metrics]
    stats = {}
    for m in methods + ["random"]:
        for ds, c, _ in cols:
            stats[(m, ds, c)] = mean_std(values(F, ds, m, c, gated))
    marks = {}
    stars = {}
    for ds, c, d in cols:
        marks[(ds, c)] = rank_marks({m: stats[(m, ds, c)][0] for m in methods}, d)
        stars[(ds, c)] = compare_to_primary(F, ds, c, d, methods, gated)
    rows = []
    for m in methods + (["random"] if add_random else []):
        if m == "ace" and rows:
            rows.append(["\\midrule"])
        row = [LABEL.get(m, m)]
        for ds, c, d in cols:
            mu, sd, n = stats[(m, ds, c)]
            if not n:
                row.append("--")
            elif m == "random":
                row.append(gray(fmt(mu, sd)))
            else:
                row.append(deco(fmt(mu, sd), marks[(ds, c)].get(m, ""), stars[(ds, c)].get(m) == "better"))
        rows.append(row)
    return rows


def median_calls(runs, m):
    v = [(r.get("calls_per_traj") or {}).get(m) for r in runs]
    v = [x for x in v if x is not None]
    if v:
        return "%.0f" % np.median(v)
    return "--"


def mean_runtime_ms(runs, m):
    key = "timing" if m == "timing_signed" else m
    v = [(r.get("runtime_sec") or {}).get(key) for r in runs]
    v = [x for x in v if x is not None]
    if v:
        return "%.0f" % (1000 * np.mean(v))
    return "--"


def t_detection(R):
    order = [("synth_W2", "semi-synthetic (MNIST strokes)", "yes"), ("synth_W3", "semi-synthetic (MNIST strokes)", "yes"),
             ("geo_W2", "semi-synthetic (GeoLife GPS)", "yes"), ("mnist_stroke", "real", "unknown a priori"),
             ("synth_W0", "semi-synthetic, negative control", "no"), ("geolife", "real", "no"),
             ("hurdat2", "real", "no"), ("cma_bst", "real", "no")]
    rows = []
    for ds, kind, expected in order:
        rs = [r for r in R if r.get("dataset") == ds]
        if not rs:
            continue
        gap = np.array([(r["acc_f"] - r["detection"]["acc_gB"]) * 100 for r in rs])
        dB = np.array([r["detection"]["deltaB"] for r in rs])
        l1 = sum(bool(r["detection"]["L1"]) for r in rs)
        g = [r for r in rs if "reliance" in r]
        gate = "%d/%d" % (sum(bool(r["reliance"]["uses_new"]) for r in g), len(g)) if g else "--"
        rows.append([DS_LABEL.get(ds, ds), kind, expected, str(len(rs)), fmt(*mean_std(gap)[:2], d=2),
                     fmt(*mean_std(dB)[:2]), "%d/%d" % (l1, len(rs)), gate])
    head = ["Dataset & Type & Beyond-$H$ knowledge & Runs & Acc. gap (pp) & $\\Delta B$ (nats) & Detected (L1) & Gate R0"]
    notes = ("Acc.\\ gap = accuracy of the black box minus accuracy of the $H$-only model. Gate R0: the black box "
             "provably relies on the planted motif (flipping its direction changes $s$ in the right direction for "
             "$\\geq 75\\%$ of trajectories). Runs = black boxes $\\times$ seeds.")
    return table_tex("Detection of beyond-vocabulary knowledge (pre-registered test L1, vocabulary B2).",
                     "tab:detection", head, rows, "llcrcccc", notes)


def rank23_cells(cfg):
    rc = cfg["rank_cells"]
    cells = [(ds, c, d) for ds in GT_DATASETS for c, d in rc["gt_metrics"]]
    cells += [(ds, c, d) for ds in REAL_DATASETS for c, d in rc["real_metrics"]]
    return cells


def t_main(F, R, cfg, gated):
    rank9 = average_ranks(F, [(ds, c, d) for ds in GT_DATASETS for c, d in GT_COLS], MAIN_METHODS, gated)
    rank23 = average_ranks(F, rank23_cells(cfg), MAIN_METHODS, gated)
    gt = F[F["dataset"].isin(GT_DATASETS)]
    if gated:
        gt = gt[gt["gate"]]
    vals = {}
    for m in MAIN_METHODS + ["random"]:
        s = gt[gt["method"] == m]
        vals[m] = {c: mean_std(s[c].values)[:2] for c, _ in GT_COLS if c in s}
    marks = {c: rank_marks({m: vals[m][c][0] for m in MAIN_METHODS if c in vals[m]}, 1) for c, _ in GT_COLS}
    mark9 = rank_marks({m: v[0] for m, v in rank9.items()}, -1)
    mark23 = rank_marks({m: v[0] for m, v in rank23.items()}, -1)
    rows = []
    for m in MAIN_METHODS + ["random"]:
        if m == "ace":
            rows.append(["\\midrule"])
        row = [LABEL.get(m, m)]
        if m == "random":
            row += ["--", "--"]
        else:
            for rk, mk in ((rank9, mark9), (rank23, mark23)):
                if m in rk:
                    row.append(deco("%.2f (%d/%d)" % rk[m], mk.get(m, "")))
                else:
                    row.append("--")
        for c, _ in GT_COLS:
            if c not in vals[m]:
                row.append("--")
            elif m == "random":
                row.append(gray(fmt(*vals[m][c])))
            else:
                row.append(deco(fmt(*vals[m][c]), marks[c].get(m, "")))
        if m == "random":
            row += ["--", "--"]
        else:
            row += [median_calls(R, m), mean_runtime_ms(R, m)]
        rows.append(row)
    head = ["Method & Avg.\\ rank (9 cells) & Avg.\\ rank (23 cells) & AUPRC & BH-AUC & comp($\\tilde s$) & "
            "Calls/traj. & Time/traj.\\ (ms)"]
    notes = ("Scores are normalised: 0 = random ranking, 1 = oracle. Avg.\\ rank: methods ranked within each "
             "(dataset, metric) cell on the runs where every method has a value, then averaged (lower is better); in "
             "parentheses the number of cells won and the number of cells. 9 cells: \\{W2, W3, geo-W2\\} $\\times$ "
             "\\{AUPRC, BH-AUC, comp($\\tilde s$)\\}. 23 pre-registered cells: \\{W2, W3, geo-W2\\} $\\times$ "
             "\\{AUPRC, BH-AUC, RMA, comp($\\tilde s$), comp($p$)\\} + \\{MNIST-stroke, GeoLife, HURDAT2, CMA-BST\\} "
             "$\\times$ \\{comp($\\tilde s$), comp($p$)\\}. TIMING and ContraLSP need gradients and are not run on "
             "MiniRocket. ACE (Ghorbani et al., 2019), adapted to trajectories and listed separately because it "
             "explains concepts rather than segments: segments at two resolutions ($J$ and $2J$) play the role of "
             "multi-resolution superpixels, each resampled to full length and scaled to the trajectory's size; the "
             "black box's penultimate representation is clustered with k-means (number of concepts tuned on the "
             "development stage, rare clusters dropped); a concept's importance in a trajectory is the score drop when "
             "all of its segments there are removed, shared over the segments it covers. Calls/traj.: measured black-box calls per explained trajectory (median over runs). "
             "Bold: best; underline: second best.")
    return table_tex("Overall comparison on the three datasets with ground-truth location (W2, W3, geo-W2; runs "
                     "passing gate R0).", "tab:main", head, rows, "lcccccrr", notes)


def random_level_note(F, gated):
    parts = []
    for ds in GT_DATASETS:
        v = values(F, ds, PRIMARY, "_random_AUPRC_new", gated)
        if len(v):
            parts.append("%.2f (%s)" % (np.mean(v), DS_LABEL[ds]))
    if not parts:
        return ""
    return " Random AUPRC: " + ", ".join(parts) + "; random BH-AUC: 0.50."


def t_gt(F, gated):
    metrics = [("AUPRC_new", 1), ("BH_AUC", 1), ("AOPC_comp_resid_norm", 1)]
    rows = metric_block(F, GT_DATASETS, metrics, MAIN_METHODS, gated)
    head = two_level_head("Method", GT_DATASETS, ["AUPRC", "BH-AUC", "comp($\\tilde s$)"])
    notes = ("$^{*}$: Ours is significantly better (paired Wilcoxon over runs, Holm-corrected within each column, "
             "$\\alpha = 0.05$)." + random_level_note(F, gated))
    return table_tex("Localisation of beyond-vocabulary evidence (mean $\\pm$ std over runs passing gate R0).",
                     "tab:gt", head, rows, "l" + "c" * 9, notes)


def t_real(F):
    datasets = ["mnist_stroke", "geolife"]
    rows = metric_block(F, datasets, [("AOPC_comp_resid_norm", 1), ("AOPC_comp_norm", 1)], MAIN_METHODS, False)
    head = two_level_head("Method", datasets, ["comp($\\tilde s$)", "comp($p$)"])
    notes = ("comp($\\tilde s$): drop of the beyond-$H$ score when the top-$k$ segments ($k = 1,2,3$) are removed; "
             "comp($p$): same on the predicted-class probability. Normalised: 0 = random subset, 1 = best subset. "
             "$^{*}$ as in Table~\\ref{tab:gt}.")
    return table_tex("Faithfulness on real datasets (normalised AOPC comprehensiveness, all runs).", "tab:real",
                     head, rows, "lcccc", notes, wide=False)


def t_ablation(F, R, gated):
    variants = ["ours_lite_sg", "ours_v18", "ours_lite_ck", "ours_sens_wk0", "ours_nosmooth", "ours_lite_sg_res",
                "ours_lite_sg_raw", "ours_removal", "ours_noresid", "kernelshap_resid", "lime_resid", "kernelshap_resid_b27", "lime_resid_b27",
                "kernelshap_lowbudget", "lime_lowbudget", "ours_lite_sgg"]
    variants = [v for v in variants if (F["method"] == v).any()]
    rows = metric_block(F, GT_DATASETS, [("AUPRC_new", 1), ("BH_AUC", 1)], variants, gated, add_random=False)
    for row, v in zip(rows, variants):
        row.append(median_calls(R, v))
    head = two_level_head("Variant", GT_DATASETS, ["AUPRC", "BH-AUC"])
    head[0] += " & \\multirow{2}{*}{Calls}"
    head[1] += " &"
    notes = ("$^{*}$: the full method is significantly better than this variant (paired Wilcoxon, Holm). "
             "Calls: measured black-box calls per explained trajectory.")
    return table_tex("Ablation study (runs passing gate R0).", "tab:ablation", head, rows, "l" + "c" * 6 + "r", notes)


def sanity_values(R, key, sub, m, datasets):
    v = []
    for r in R:
        if r.get("dataset") in datasets:
            x = ((r.get(key) or {}).get(m) or {}).get(sub)
            if x is not None and np.isfinite(x):
                v.append(x)
    return v


def t_sanity(R):
    methods = ["ours_lite_sg", "kernelshap", "lime", "timing_signed"]
    datasets = ["synth_W2", "synth_W3", "mnist_stroke", "geolife"]
    cols = []
    for m in methods:
        rnd = mean_std(sanity_values(R, "randomization", "spearman_abs", m, datasets))
        rob = mean_std(sanity_values(R, "robustness", "spearman", m, datasets))
        cx = [(r.get("complexity") or {}).get(m) for r in R if r.get("dataset") in datasets]
        ent = mean_std([x for x in cx if x is not None])
        cols.append((rnd, rob, ent))
    rows = [[LABEL[m]] for m in methods]
    for j, direction in ((0, -1), (1, 1), (2, -1)):
        mk = rank_marks({m: cols[i][j][0] for i, m in enumerate(methods)}, direction)
        for i, m in enumerate(methods):
            mu, sd, n = cols[i][j]
            rows[i].append(deco(fmt(mu, sd), mk.get(m, "")) if n > 1 else "--")
    head = ["Method & Model randomisation $\\rho$ ($\\downarrow$) & Input-noise stability $\\rho$ ($\\uparrow$) & "
            "Entropy ($\\downarrow$)"]
    notes = ("Model randomisation (Adebayo et al., 2018): Spearman correlation between $|I|$ for the trained and the "
             "re-initialised black box. Stability: Spearman between explanations of a trajectory and of a copy with "
             "Gaussian noise ($\\sigma = 0.02\\times$ RMS radius), on trajectories whose predicted class does not "
             "change. Entropy (Bhatt et al., 2020) of $|I|$ normalised by $\\log J$.")
    return table_tex("Sanity check, stability and complexity (W2, W3, MNIST-stroke, GeoLife).", "tab:sanity", head,
                     rows, "lccc", notes, wide=False)


def t_appendix(F, gated):
    metrics = [("AOPC_comp_norm", 1), ("RMA_new", 1), ("RMA_H", -1)]
    rows = metric_block(F, GT_DATASETS, metrics, MAIN_METHODS, gated)
    head = two_level_head("Method", GT_DATASETS, ["comp($p$)", "RMA", "RMA$_H\\downarrow$"])
    notes = ("RMA: relevance mass accuracy (Arras et al., 2022), computed on $|I|$ so that signed and unsigned "
             "methods are scored alike. RMA$_H$: mass on the inside-$H$ (loop) segments, lower is better.")
    return table_tex("Complementary metrics (runs passing gate R0).", "tab:app-metrics", head, rows, "l" + "c" * 9,
                     notes)


def t_leak(F):
    methods = ["ours_lite_sg", "kernelshap", "lime", "timing", "timing_signed", "ace"]
    datasets = ["synth_W0", "mnist_stroke", "geolife", "hurdat2", "cma_bst"]
    datasets = [d for d in datasets if (F["dataset"] == d).any()]
    rows = [[LABEL[m]] for m in methods]
    for ds in datasets:
        faithful = faithful_set(F, ds, methods)
        ok = [m for m in methods if m in faithful]
        stats = {m: mean_std(values(F, ds, m, "H_leak_rf_rho", False)) for m in methods}
        mk = rank_marks({m: stats[m][0] for m in ok}, -1)
        stars = compare_to_primary(F, ds, "H_leak_rf_rho", -1, [PRIMARY] + [m for m in ok if m != PRIMARY], False)
        for i, m in enumerate(methods):
            mu, sd, n = stats[m]
            if not n:
                rows[i].append("--")
            elif m not in faithful:
                rows[i].append(gray(fmt(mu, sd)) + "$^\\dagger$")
            else:
                rows[i].append(deco(fmt(mu, sd), mk.get(m, ""), stars.get(m) == "better"))
    head = ["Method & " + " & ".join(DS_LABEL[d] for d in datasets)]
    notes = ("Only methods whose explanations are better than random are compared (near-random explanations "
             "trivially show no leakage; XAI4Traj and ContraLSP are omitted). $^\\dagger$: not faithful on this "
             "dataset (comp($p$) not significantly above random, one-sided Wilcoxon, Holm), not ranked. $^{*}$: Ours "
             "significantly lower.")
    return table_tex("Leakage into the human vocabulary (Spearman between $|I_j|$ and the change of an independent "
                     "$H$-only random forest when segment $j$ is removed; lower is better).", "tab:app-leak", head,
                     rows, "l" + "c" * len(datasets), notes)


def t_sensitivity(F, gated):
    settings = [("ours_lite_sg", "default"), ("ours_sens_ws0.25", "$w_s = 0.25$"), ("ours_sens_ws1", "$w_s = 1$"),
                ("ours_sens_wk0", "$w_k = 0$"), ("ours_sens_wk0.5", "$w_k = 0.5$"),
                ("ours_sens_sig0.2", "$\\sigma = 0.2$"), ("ours_sens_sig0.8", "$\\sigma = 0.8$")]
    rows = []
    for v, lab in settings:
        if not (F["method"] == v).any():
            continue
        row = [lab]
        for ds in ("synth_W2", "synth_W3"):
            for c in ("AUPRC_new", "BH_AUC"):
                mu, sd, n = mean_std(values(F, ds, v, c, gated))
                row.append(fmt(mu, sd) if n else "--")
        rows.append(row)
    head = two_level_head("Setting", ["synth_W2", "synth_W3"], ["AUPRC", "BH-AUC"])
    return table_tex("Hyper-parameter sensitivity of Ours.", "tab:app-sens", head, rows, "lcccc", wide=False)


def pooled_gt(F, m, col, gated):
    v = []
    for ds in GT_DATASETS:
        v.extend(values(F, ds, m, col, gated))
    return mean_std(v)


def t_factorial(F, gated):
    rows_spec = [("Our algorithm", "ours_lite_sg_raw", "ours_lite_sg_res"), ("KernelSHAP", "kernelshap", "kernelshap_resid"),
                 ("LIME", "lime", "lime_resid")]
    cols = [("AUPRC_norm", 0), ("AUPRC_norm", 1), ("BH_AUC_norm", 0), ("BH_AUC_norm", 1)]
    rows = []
    for name, on_s, on_st in rows_spec:
        row = [name]
        for col, target in cols:
            mu, sd, n = pooled_gt(F, on_st if target else on_s, col, gated)
            row.append(fmt(mu, sd) if n else "--")
        rows.append(row)
    full = ["\\textbf{Ours} (consensus of $s$ and $\\tilde s$)"]
    for col, target in cols:
        mu, sd, n = pooled_gt(F, PRIMARY, col, gated)
        full.append(fmt(mu, sd) if (n and target) else "--")
    rows.append(full)
    head = ["\\multirow{2}{*}{Algorithm} & \\multicolumn{2}{c}{AUPRC (normalised)} & \\multicolumn{2}{c}{BH-AUC (normalised)}",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} & target $s$ & target $\\tilde s$ & target $s$ & target $\\tilde s$"]
    notes = ("Same black-box calls within each algorithm; only the explained target changes ($s$: black-box score; "
             "$\\tilde s = s - \\hat m(H)$). Pooled over W2, W3 and geo-W2, runs passing gate R0. 0 = random, 1 = oracle.")
    return table_tex("Target $\\times$ algorithm: where the gain comes from.", "tab:app-factorial", head, rows, "lcccc",
                     notes, wide=False)


VOCABS = [("B2", "$H$ = B2 (default)"), ("B2o", "$H$ + oracle feature of the motif"), ("B2m", "$H$ $-$ curvature features")]


def vocab_entry(r, tier):
    if tier == "B2":
        det = r["detection"]
        loc = (r.get("localization") or {}).get(PRIMARY, {})
    else:
        vc = (r.get("vocab_control") or {}).get(tier)
        if not vc:
            return None
        det = vc["detection"]
        loc = vc["localization"]
    return bool(det.get("L1")), loc.get("AUPRC_new"), loc.get("BH_AUC")


def t_vocabulary(R, gated):
    datasets = ["synth_W0", "synth_W2", "synth_W3", "synth_W4", "geo_W2"]
    rows = []
    for ds in datasets:
        rs = [r for r in R if r.get("dataset") == ds and r.get("vocab_control")]
        if not rs:
            continue
        row = [DS_LABEL.get(ds, ds)]
        for tier, _ in VOCABS:
            entries = [vocab_entry(r, tier) for r in rs]
            entries = [e for e in entries if e is not None]
            row.append("%d/%d" % (sum(e[0] for e in entries), len(entries)) if entries else "--")
            loc_rs = rs
            if gated and ds in GT_DATASETS:
                loc_rs = [r for r in rs if (r.get("reliance") or {}).get("uses_new")]
            loc_entries = [vocab_entry(r, tier) for r in loc_rs]
            loc_entries = [e for e in loc_entries if e is not None]
            for k in (1, 2):
                mu, sd, n = mean_std([e[k] for e in loc_entries if e[k] is not None])
                row.append(fmt(mu, sd, 2) if n else "--")
        rows.append(row)
    top = "\\multirow{2}{*}{Dataset}"
    rules = ""
    for i, (_, label) in enumerate(VOCABS):
        top += " & \\multicolumn{3}{c}{%s}" % label
        rules += "\\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i)
    head = [top, rules + " & " + " & ".join(["L1", "AUPRC", "BH-AUC"] * 3)]
    notes = ("The same trajectories are explained with the vocabulary changed. Adding an oracle feature that describes "
             "the planted motif moves that knowledge inside $H$: test L1 should stop firing and Ours should stop pointing at "
             "the motif (AUPRC towards random, BH-AUC towards 0.5). Removing the curvature features moves the loop motif "
             "outside $H$: L1 should fire even on W0, and Ours should move to the loop (BH-AUC below 0.5). L1: runs where the "
             "beyond-$H$ test fires; AUPRC and BH-AUC of Ours w.r.t.\\ the planted motif.")
    return table_tex("Vocabulary control: explanations are relative to $H$.", "tab:app-vocab", head, rows,
                     "l" + "c" * 9, notes)


def t_mhat(F, R, gated):
    variants = [("ours_lite_sg", "default (boosting on all of C, smoothed)", None), ("ours_nosmooth", "no smoothing", None),
                ("ours_mhat_ridge", "ridge regression", "ridge"), ("ours_mhat_shallow", "shallow boosting (depth 2)", "shallow"),
                ("ours_mhat_c25", "boosting on 25\\% of C", "c25"), ("ours_mhat_c10", "boosting on 10\\% of C", "c10")]
    rows = []
    for m, label, key in variants:
        if not (F["method"] == m).any():
            continue
        row = [label]
        for ds in GT_DATASETS:
            for c in ("AUPRC_new", "BH_AUC"):
                mu, sd, n = mean_std(values(F, ds, m, c, gated))
                row.append(fmt(mu, sd) if n else "--")
        if key is None:
            r2 = [r["detection"]["mhat_R2"] for r in R if r.get("dataset") in GT_DATASETS]
        else:
            r2 = [(r.get("mhat_variants_R2") or {}).get(key) for r in R if r.get("dataset") in GT_DATASETS]
        mu, sd, n = mean_std([x for x in r2 if x is not None])
        row.append(fmt(mu, sd, 2) if n else "--")
        rows.append(row)
    head = two_level_head("$\\hat m$", GT_DATASETS, ["AUPRC", "BH-AUC"])
    head[0] += " & \\multirow{2}{*}{$R^2(\\hat m)$}"
    head[1] += " &"
    notes = "Same black-box calls for every row; only the model of the part of $s$ explained by $H$ changes."
    return table_tex("Robustness of Ours to the quality of $\\hat m$ (runs passing gate R0).", "tab:app-mhat", head, rows,
                     "l" + "c" * 7, notes)


CONCEPT_DATASETS = GT_DATASETS + ["mnist_stroke", "geolife", "hurdat2", "cma_bst"]


def concept_table(CF, col, direction, caption, label, notes, gated):
    datasets = []
    if not CF.empty and col in CF:
        datasets = [d for d in CONCEPT_DATASETS if (CF["dataset"] == d).any()]
    methods = MAIN_METHODS + ["random", "oracle"]
    rows = [[LABEL.get(m, m)] for m in methods]
    for ds in datasets:
        stats = {m: mean_std(values(CF, ds, m, col, gated)) for m in methods}
        mk = rank_marks({m: stats[m][0] for m in MAIN_METHODS}, direction)
        stars = compare_to_primary(CF, ds, col, direction, MAIN_METHODS, gated)
        for i, m in enumerate(methods):
            mu, sd, n = stats[m]
            if not n:
                rows[i].append("--")
            elif m in ("random", "oracle"):
                rows[i].append(gray(fmt(mu, sd)))
            else:
                rows[i].append(deco(fmt(mu, sd), mk.get(m, ""), stars.get(m) == "better"))
    head = ["Method & " + " & ".join(DS_LABEL.get(d, d) for d in datasets)]
    return table_tex(caption, label, head, rows, "l" + "c" * len(datasets), notes)


def t_concept_db(CF, gated):
    notes = ("Each method's top segments (strongest evidence for each class, on the explained pairs) are turned into a "
             "concept feature (maximum plus minimum cosine similarity between the segments' contrast template and the "
             "trajectory's sliding windows, for the normal-angle and the progress profiles), added to $H$, and the "
             "$H$-only model is refitted. Value: drop of the black box's log-likelihood advantage over the $H$-only "
             "model ($\\Delta B$, nats per trajectory) on held-out trajectories never used to build the concept; higher = "
             "the concept carries more of the knowledge the black box uses beyond $H$. Runs where the black box beats $H$ "
             "($\\Delta B > 0.01$ nats; with ground truth, runs passing gate R0). Random: concepts from random "
             "segments. Oracle: concept from the true motif window. $^{*}$: Ours significantly higher (paired Wilcoxon, "
             "Holm).")
    return concept_table(CF, "dB_drop", 1, "Vocabulary expansion: how much of the black box's advantage over $H$ does "
                         "the discovered concept recover?", "tab:app-concept", notes, gated)


def t_concept_ge(CF, gated):
    notes = ("Drop of the matched-pair win rate of the beyond-$H$ score, $A_Q - A'_Q$, when the concept is added to $H$ "
             "(same held-out trajectories), on runs with $A_Q \\geq 0.55$. Higher = the concept explains more of the "
             "beyond-$H$ ranking. $^{*}$ as in "
             "Table~\\ref{tab:app-concept}.")
    return concept_table(CF, "A_drop", 1, "Vocabulary expansion measured by the matched-pair test.",
                         "tab:app-concept-ge", notes, gated)


def t_ace(F, R, gated, preset):
    from ..config import load_selection
    variants = [v for v in ["ace", "ace_global"] if (F["method"] == v).any()]
    metrics = [("AUPRC_norm", 1), ("BH_AUC_norm", 1), ("AOPC_comp_norm", 1)]
    rows = metric_block(F, GT_DATASETS, metrics, variants, gated, add_random=False)
    rows = [r for r in rows if r != ["\\midrule"]]
    for row, v in zip(rows, variants):
        row.append(median_calls(R, v))
    head = two_level_head("Variant", GT_DATASETS, ["AUPRC", "BH-AUC", "comp($p$)"])
    head[0] += " & \\multirow{2}{*}{Calls}"
    head[1] += " &"
    sel = load_selection(preset) or {}
    tuning = sel.get("ace_table") or {}
    parts = ["%s concepts: %.3f" % (k, v["comp_p_norm"]) for k, v in sorted(tuning.items(), key=lambda kv: int(kv[0]))
             if v.get("n")]
    notes = ("Local (row 1, used in all other tables): a concept's importance is measured in each trajectory. Global: "
             "one importance per concept, averaged over a pool of calibration trajectories, as in the original ACE. "
             "Scores normalised (0 = random, 1 = oracle). $^{*}$: Ours significantly better (paired Wilcoxon, Holm). "
             "Calls include the embeddings of the segment patches.")
    if parts:
        notes += (" Number of concepts chosen on the development stage by normalised comp($p$), the same rule as "
                  "ContraLSP's $\\lambda_1$: " + "; ".join(parts) + ".")
    return table_tex("ACE variants (runs passing gate R0).", "tab:app-ace", head, rows, "l" + "c" * 9 + "r", notes)


SUMMARY_COLS = ["AUPRC_new", "AUPRC_norm", "BH_AUC", "BH_AUC_norm", "RMA_new", "RMA_H", "AOPC_comp", "AOPC_comp_norm",
                "AOPC_comp_resid", "AOPC_comp_resid_norm", "H_leak_rf_rho", "calls"]


def write_summary(F, path, gated):
    rows = []
    for ds in sorted(F["dataset"].unique()):
        for m in sorted(F["method"].unique()):
            for c in SUMMARY_COLS:
                mu, sd, n = mean_std(values(F, ds, m, c, gated))
                if n:
                    rows.append("%s,%s,%s,%.6f,%.6f,%d" % (ds, m, c, mu, sd, n))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("dataset,method,metric,mean,std,n\n" + "\n".join(rows) + "\n")


def make_tables(preset):
    cfg = base_config(preset)
    gated = preset == "full"
    out = os.path.join(os.path.dirname(stage_dir(preset, "final")), "paper", "tables")
    os.makedirs(out, exist_ok=True)
    R = load_runs([stage_dir(preset, "final")])
    R = [r for r in R if not r.get("sweep_kind")]
    F = frame(R)
    CF = concept_frame(R)
    write_summary(F, os.path.join(out, "summary.csv"), gated)
    builders = [("T1_detection", t_detection, (R,)), ("T2_main", t_main, (F, R, cfg, gated)),
                ("T3_gt", t_gt, (F, gated)), ("T4_real", t_real, (F,)), ("T5_ablation", t_ablation, (F, R, gated)),
                ("T6_sanity", t_sanity, (R,)), ("A1_appendix_metrics", t_appendix, (F, gated)),
                ("A2_leak", t_leak, (F,)), ("A3_sensitivity", t_sensitivity, (F, gated)),
                ("A4_factorial", t_factorial, (F, gated)), ("A5_vocabulary", t_vocabulary, (R, gated)),
                ("A6_mhat", t_mhat, (F, R, gated)), ("A7_concept_deltaB", t_concept_db, (CF, gated)),
                ("A8_concept_GE", t_concept_ge, (CF, gated)), ("A9_ace", t_ace, (F, R, gated, preset))]
    done = []
    errors = []
    for name, build, args in builders:
        try:
            tex = build(*args)
        except Exception as e:
            errors.append("%s: %r" % (name, e))
            continue
        with open(os.path.join(out, name + ".tex"), "w", encoding="utf-8") as fh:
            fh.write(tex)
        done.append(name)
    with open(os.path.join(out, "all_tables.tex"), "w", encoding="utf-8") as fh:
        fh.write("".join("\\input{%s}\n" % n for n in done))
    with open(os.path.join(out, "_errors.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(errors) + "\n" if errors else "no errors\n")
    print("tables: %d written, %d errors -> %s" % (len(done), len(errors), out))
