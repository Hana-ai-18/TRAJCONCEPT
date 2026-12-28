import numpy as np


def bounds(L, J):
    return np.round(np.linspace(0, L - 1, J + 1)).astype(int)


def shifted_bounds(L, J):
    b = bounds(L, J)
    mid = np.round((b[:-1] + b[1:]) / 2).astype(int)
    return np.unique(np.concatenate([[0], mid, [L - 1]]))


def straighten(P, j, b):
    i0 = b[j]
    i1 = b[j + 1]
    u = np.linspace(0.0, 1.0, i1 - i0 + 1)[:, None]
    out = P.copy()
    out[i0:i1 + 1] = P[i0] + u * (P[i1] - P[i0])
    return out


def straighten_mask(P, keep, b):
    out = P.copy()
    for j, k in enumerate(keep):
        if not k:
            out = straighten(out, j, b)
    return out


def resample_curve(S, n):
    if len(S) == n:
        return S
    u = np.linspace(0, len(S) - 1, n)
    x = np.interp(u, np.arange(len(S)), S[:, 0])
    y = np.interp(u, np.arange(len(S)), S[:, 1])
    return np.stack([x, y], axis=1)


def splice_similarity(P, seg, j, b):
    i0 = b[j]
    i1 = b[j + 1]
    seg = resample_curve(np.asarray(seg, float), i1 - i0 + 1)
    zs = seg[:, 0] + 1j * seg[:, 1]
    a0 = P[i0, 0] + 1j * P[i0, 1]
    a1 = P[i1, 0] + 1j * P[i1, 1]
    d = zs[-1] - zs[0]
    out = P.copy()
    if abs(d) < 1e-9 or abs(a1 - a0) < 1e-9:
        return out
    w = (zs - zs[0]) * ((a1 - a0) / d) + a0
    out[i0:i1 + 1] = np.stack([w.real, w.imag], axis=1)
    return out


def window_to_segments(win, b):
    J = len(b) - 1
    g = np.zeros(J, bool)
    if win is None or win[0] < 0:
        return g
    s, e = win
    for j in range(J):
        if min(e, b[j + 1]) - max(s, b[j]) > 0:
            g[j] = True
    return g


def boundary_weights(b, j):
    J = len(b) - 1
    w = np.ones(b[j + 1] - b[j] + 1)
    if j > 0:
        w[0] = 0.5
    if j < J - 1:
        w[-1] = 0.5
    return w


def points_to_segments(point_imp, b):
    J = len(b) - 1
    a = np.abs(np.asarray(point_imp, float))
    s = np.zeros(J)
    for j in range(J):
        s[j] = (a[b[j]:b[j + 1] + 1] * boundary_weights(b, j)).sum()
    total = s.sum()
    if total > 0:
        return s / total
    return s


def points_to_segments_signed(point_imp, b):
    J = len(b) - 1
    a = np.asarray(point_imp, float)
    s = np.zeros(J)
    for j in range(J):
        s[j] = (a[b[j]:b[j + 1] + 1] * boundary_weights(b, j)).sum()
    return s


def grid_to_points(I, bd, L):
    n, K = I.shape
    pt = np.zeros((n, L))
    for j in range(K):
        a = bd[j]
        e = bd[j + 1]
        pt[:, a:e] += I[:, [j]] / (e - a)
    return pt


def points_to_grid(pt, bd):
    cols = [pt[:, bd[j]:bd[j + 1]].sum(1) for j in range(len(bd) - 1)]
    return np.stack(cols, 1)


def segment_sums(values, b):
    J = len(b) - 1
    out = np.zeros(J)
    for j in range(J):
        end = b[j + 1] + 1 if j == J - 1 else b[j + 1]
        out[j] = values[b[j]:end].sum()
    return out
