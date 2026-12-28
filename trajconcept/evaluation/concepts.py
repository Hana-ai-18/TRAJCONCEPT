import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.segments import bounds
from ..models.hmodels import HClassifier, loglik_binary
from .detection import matched_test
from .faithfulness import is_signed

EPS = 1e-9
BLOCKS = ("normal", "progress")


def window_profiles(P, w, block):
    P = np.asarray(P, np.float64)
    L = P.shape[1]
    idx = np.arange(L - w)[:, None] + np.arange(w + 1)[None, :]
    Q = P[:, idx]
    step = np.linalg.norm(np.diff(Q, axis=2), axis=-1)
    length = step.sum(-1, keepdims=True) + EPS
    if block == "progress":
        cum = np.concatenate([np.zeros(step.shape[:2] + (1,)), np.cumsum(step, -1)], -1)
        return cum / length - np.arange(w + 1) / w
    chord = Q[:, :, -1] - Q[:, :, 0]
    u = chord / (np.linalg.norm(chord, axis=-1, keepdims=True) + EPS)
    normal = np.stack([-u[..., 1], u[..., 0]], -1)
    dev = ((Q - Q[:, :, :1]) * normal[:, :, None, :]).sum(-1) / length
    k = np.arange(w + 1) - w / 2.0
    basis = np.stack([np.ones(w + 1), k ** 2], 1)
    proj = basis @ np.linalg.pinv(basis)
    return dev - dev @ proj.T


def candidate_windows(P_i, j, b, w, block):
    L = P_i.shape[0]
    lo = max(0, int(b[j]) - w // 2)
    hi = min(L - 1 - w, int(b[j + 1]) - w // 2)
    starts = np.arange(lo, max(lo, hi) + 1)
    return window_profiles(P_i[None], w, block)[0, starts]


def first_component(X):
    Xc = X - X.mean(0)
    try:
        return np.linalg.svd(Xc, full_matrices=False)[2][0]
    except np.linalg.LinAlgError:
        return np.zeros(X.shape[1])


def aligned_profiles(P, idx, seg, b, w, block, iters=6):
    cands = [candidate_windows(P[i], j, b, w, block) for i, j in zip(idx, seg)]
    pick = np.array([len(c) // 2 for c in cands])
    for _ in range(iters):
        X = np.stack([c[k] for c, k in zip(cands, pick)])
        v = first_component(X)
        centre = X.mean(0)
        new = np.array([int(np.argmax(np.abs((c - centre) @ v))) for c in cands])
        if np.array_equal(new, pick):
            break
        pick = new
    return np.stack([c[k] for c, k in zip(cands, pick)])


def two_templates(fa, fb):
    return {"contrast": fa.mean(0) - fb.mean(0), "pca": first_component(np.vstack([fa, fb]))}


def templates_from_segments(P, A, B, ja, jb, b, w):
    out = {}
    for block in BLOCKS:
        X = aligned_profiles(P, np.concatenate([A, B]), np.concatenate([ja, jb]), b, w, block)
        out[block] = two_templates(X[:len(A)], X[len(A):])
    return out


def profile_at(P_i, centre, w, block):
    L = P_i.shape[0]
    a = int(np.clip(int(round(centre)) - w // 2, 0, L - 1 - w))
    return window_profiles(P_i[None], w, block)[0, a]


def templates_from_windows(P, A, B, wa, wb, w):
    out = {}
    for block in BLOCKS:
        fa = [profile_at(P[i], (s + e) / 2.0, w, block) for i, (s, e) in zip(A, wa) if s >= 0]
        fb = [profile_at(P[i], (s + e) / 2.0, w, block) for i, (s, e) in zip(B, wb) if s >= 0]
        if len(fa) < 3 or len(fb) < 3:
            return None
        out[block] = two_templates(np.stack(fa), np.stack(fb))
    return out


def matched_filter(Wp, tau, w):
    t = tau / (np.linalg.norm(tau) + EPS)
    S = Wp @ t
    k1 = np.argmax(np.abs(S), axis=1)
    v1 = S[np.arange(len(S)), k1]
    S2 = S.copy()
    S2[np.abs(np.arange(S.shape[1])[None, :] - k1[:, None]) <= w] = 0.0
    v2 = S2[np.arange(len(S)), np.argmax(np.abs(S2), axis=1)]
    return v1, v1 * v2


def cosine_presence(Wp, tau):
    t = tau / (np.linalg.norm(tau) + EPS)
    norms = np.linalg.norm(Wp, axis=-1) + EPS
    cos = (Wp @ t) / norms
    return cos.max(1) + cos.min(1)


def concept_features(P, taus_by_window, templates=("cosine",), interaction=False):
    cols = []
    for w, taus in taus_by_window.items():
        for block in BLOCKS:
            Wp = window_profiles(P, w, block)
            for key in templates:
                if key == "cosine":
                    cols.append(cosine_presence(Wp, taus[block]["contrast"]))
                    continue
                first, product = matched_filter(Wp, taus[block][key], w)
                cols.append(first)
                if interaction:
                    cols.append(product)
    return np.column_stack(cols)


def top_segments(M_a, M_b, signed):
    if signed:
        return np.argmax(M_a, 1), np.argmin(M_b, 1)
    return np.argmax(np.abs(M_a), 1), np.argmax(np.abs(M_b), 1)


def student_agreement(X, target, seed):
    if np.bincount(np.asarray(target, int), minlength=2).min() < 5:
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    pred = cross_val_predict(clf, X, target, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return (pred == target).astype(float)


def bootstrap_ci(d, seed, n_boot=1000):
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return [float(x) for x in np.quantile(bs, [0.025, 0.975])]


def gain(X_new, X_old, target, EQ, seed):
    old = student_agreement(X_old[EQ], target[EQ], seed)
    if old is None:
        return float("nan"), [float("nan"), float("nan")]
    new = student_agreement(X_new[EQ], target[EQ], seed)
    d = new - old
    return float(d.mean()), bootstrap_ci(d, seed)


def delta_B(s, H, y, split, EQ, seed):
    Ttr, Tval, C, _ = split
    TC = np.concatenate([Ttr, C])
    g = HClassifier("hgb", seed).fit(H[TC], y[TC], H[Tval], y[Tval]).s(H)
    gap = loglik_binary(s[EQ], y[EQ]) - loglik_binary(g[EQ], y[EQ])
    acc = float(np.mean((g[EQ] > 0) == y[EQ]))
    return float(gap.mean()), acc


def segment_choices(imps_ab, n, methods, J, seed):
    out = {}
    for m in methods:
        if m in imps_ab:
            out[m] = top_segments(imps_ab[m][:n], imps_ab[m][n:], is_signed(m))
    rng = np.random.default_rng(seed + 5)
    out["random"] = (rng.integers(0, J, n), rng.integers(0, J, n))
    return out


def concept_loop(cfg, data, s, split, context, pex, imps_ab, methods, seed):
    P = data["P"]
    H = data["H"]
    y = data["y"]
    groups = data["groups"]
    _, _, C, E = split
    J = cfg["J"]
    L = cfg["L"]
    b = bounds(L, J)
    seg_len = b[1] - b[0]
    widths = sorted({int(round(f * seg_len)) for f in cfg["concept"]["window_factors"]})
    used = set(pex.reshape(-1).tolist())
    EQ = np.array([i for i in E if i not in used])
    if len(EQ) < 60:
        return {"note": "too few held-out trajectories (%d)" % len(EQ)}
    gs = context["gs"]
    top = context["top"]
    base, _, _, _ = matched_test(s, H, y, groups, EQ, C, gs, top, cfg, seed)
    dB0, acc0 = delta_B(s, H, y, split, EQ, seed)
    acc_f = float(np.mean((s[EQ] > 0) == y[EQ]))
    defined_ge = bool(base["A"] >= 0.5 + cfg["concept"]["min_gap"])
    defined_db = bool(dB0 > cfg["concept"]["min_delta_B"])
    out = {"A_Q": base["A"], "m_Q": base["m"], "n_EQ": int(len(EQ)), "deltaB_Q": dB0, "acc_H_Q": acc0,
           "acc_f_Q": acc_f, "GE_defined": defined_ge, "dB_defined": defined_db, "widths": widths, "methods": {}}
    n = len(pex)
    A = pex[:, 0]
    B = pex[:, 1]
    choices = segment_choices(imps_ab, n, methods, J, seed)
    taus = {}
    for m, (ja, jb) in choices.items():
        taus[m] = {w: templates_from_segments(P, A, B, ja, jb, b, w) for w in widths}
    if "win_new" in data:
        oracle = {w: templates_from_windows(P, A, B, data["win_new"][A], data["win_new"][B], w) for w in widths}
        if all(v is not None for v in oracle.values()):
            taus["oracle"] = oracle
    f_label = (s > 0).astype(int)
    for m, tau in taus.items():
        c = concept_features(P, tau, cfg["concept"]["templates"], cfg["concept"]["interaction"])
        Hc = np.column_stack([H, c])
        r, _, _, _ = matched_test(s, Hc, y, groups, EQ, C, gs, top, cfg, seed)
        dB1, acc1 = delta_B(s, Hc, y, split, EQ, seed)
        row = {"A_Q_with_concept": r["A"], "m": r["m"], "deltaB_with_concept": dB1, "acc_H_with_concept": acc1}
        row["A_drop"] = base["A"] - r["A"]
        row["dB_drop"] = dB0 - dB1
        row["GE"] = (base["A"] - r["A"]) / (base["A"] - 0.5) if defined_ge else float("nan")
        row["dB_closed"] = (dB0 - dB1) / dB0 if defined_db else float("nan")
        row["teach_gain_f"], row["teach_gain_f_ci"] = gain(Hc, H, f_label, EQ, seed)
        row["label_gain_y"], row["label_gain_y_ci"] = gain(Hc, H, y, EQ, seed + 1)
        out["methods"][m] = row
    return out
