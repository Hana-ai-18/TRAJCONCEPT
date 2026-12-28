import numpy as np
import torch

from trajconcept.data.segments import (bounds, grid_to_points, points_to_grid, shifted_bounds, splice_similarity,
                                       straighten_mask)
from trajconcept.data.vocabulary import compute_H
from trajconcept.evaluation import stats
from trajconcept.evaluation.detection import match_pairs
from trajconcept.explain.baselines import kernelshap, lime_kernel, lime_segments
from trajconcept.explain.ours import consensus, lite_ck, lite_sg
from trajconcept.models.blackbox import BlackBox, channels_trajformer
from trajconcept.models.hmodels import HClassifier, fit_mhat


def toy_trajectories(n=6, L=48, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, L)
    P = []
    for k in range(n):
        y = 0.15 * np.sin(2 * np.pi * (2 + k) * t) + 0.02 * rng.standard_normal(L)
        P.append(np.stack([t * 3, y], 1))
    return np.stack(P).astype(np.float32), np.full(n, 47.0)


class SegmentScorer:
    def __init__(self):
        self.b = bounds(48, 8)
        self.calls = 0

    def s(self, P, T):
        self.calls += len(P)
        P = np.asarray(P, float)
        seg = P[:, self.b[2]:self.b[3] + 1]
        return 20 * np.abs(np.diff(seg, 2, axis=1)).sum((1, 2))

    def st(self, P, T):
        s = self.s(P, T)
        return s, s


def test_kernelshap_efficiency():
    sc = SegmentScorer()
    P, T = toy_trajectories(2)
    phi, _ = kernelshap(sc, P, T, 8, 48, 256, 0)
    b = bounds(48, 8)
    for i in range(len(P)):
        fx = sc.s(P[i:i + 1], T[:1])[0]
        f0 = sc.s(straighten_mask(P[i], np.zeros(8, bool), b)[None], T[:1])[0]
        assert abs(phi[i].sum() - (fx - f0)) < 1e-3 * max(1, abs(fx - f0))
        assert np.argmax(np.abs(phi[i])) == 2


def test_lime_kernel_and_recovery():
    from lime import lime_image
    d = np.linspace(0, 1, 11)
    assert np.allclose(lime_image.LimeImageExplainer(random_state=0).base.kernel_fn(d), lime_kernel(d))
    sc = SegmentScorer()
    P, T = toy_trajectories(2)
    w, _ = lime_segments(sc, P, T, 8, 48, 256, 0)
    assert all(np.argmax(np.abs(w[i])) == 2 for i in range(len(P)))


def test_shifted_grid_and_conservation():
    L, J = 48, 8
    b = bounds(L, J)
    bs = shifted_bounds(L, J)
    assert bs[0] == 0 and bs[-1] == L - 1 and len(bs) == J + 2 and np.all(np.diff(bs) > 0)
    assert all(b[j] < bs[j + 1] < b[j + 1] for j in range(J))
    I = np.random.default_rng(0).normal(size=(3, J + 1))
    assert np.allclose(points_to_grid(grid_to_points(I, bs, L), b).sum(1), I.sum(1))


def test_consensus_and_lite_sg_reduces_to_lite_ck():
    dS = np.array([[0.5, -0.2, 0.3, 0.0, 0.1]])
    dR = np.array([[0.3, -0.4, -0.1, 0.2, 0.0]])
    assert np.allclose(consensus(dS, dR), [[0.3, -0.2, 0.0, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    n, J, L = 4, 8, 48

    def comp():
        return {"v0": rng.normal(size=n), "loo": rng.normal(size=(n, J)), "keep": rng.normal(size=(n, J)),
                "empty": rng.normal(size=n), "shift": rng.normal(size=(n, J + 1))}
    raw = comp()
    res = comp()
    assert np.allclose(lite_sg(raw, res, 0.0, 0.25, L, J), lite_ck(raw, res, 0.25))


def test_splice_keeps_endpoints():
    rng = np.random.default_rng(0)
    L, J = 48, 8
    b = bounds(L, J)
    P = rng.normal(size=(L, 2)).cumsum(0)
    seg = rng.normal(size=(7, 2)).cumsum(0)
    for j in range(J):
        Q = splice_similarity(P, seg, j, b)
        outside = np.r_[0:b[j], b[j + 1] + 1:L]
        assert np.allclose(Q[b[j]], P[b[j]]) and np.allclose(Q[b[j + 1]], P[b[j + 1]])
        assert np.allclose(Q[outside], P[outside])


def test_null_world_detection_is_near_half():
    rng = np.random.default_rng(0)
    n, d = 6000, 6
    H = rng.normal(size=(n, d))
    g = 1.5 * np.sin(H[:, 0]) + H[:, 1] * H[:, 2] - 0.8 * np.abs(H[:, 3])
    y = (rng.random(n) < 1 / (1 + np.exp(-g))).astype(int)
    idx = rng.permutation(n)
    Ttr, Tval, C, E = idx[:1800], idx[1800:2100], idx[2100:4200], idx[4200:]
    s = HClassifier("hgb", 0).fit(H[Ttr], y[Ttr], H[Tval], y[Tval]).s(H)
    mh, r2 = fit_mhat(H[C], s[C], 0)
    zB = HClassifier("hgb", 1).fit(H[Ttr], y[Ttr], H[Tval], y[Tval]).s(H)
    Z = np.column_stack([mh.predict(H), zB, H])
    Z = (Z - Z[C].mean(0)) / Z[C].std(0)
    pairs, _ = match_pairs(Z[E], y[E], np.arange(len(E)), 0.2, 0.5, 0)
    pe = E[pairs]
    st = s - mh.predict(H)
    A = stats.wins(st[pe[:, 0]], st[pe[:, 1]], 0) / len(pe)
    assert r2 > 0.9 and A < 0.62


def test_vocabulary_and_trajformer_inputs():
    P, T = toy_trajectories(4)
    H1, names = compute_H(P, T, "B2")
    H2, _ = compute_H(P, T, "B2")
    assert np.allclose(H1, H2) and len(names) == H1.shape[1] == 33
    x, dis = channels_trajformer(torch.tensor(P), torch.tensor(T, dtype=torch.float32))
    assert float(x[..., [0, 1, 3, 4]].abs().sum()) > 0 and float(dis.abs().sum()) > 0


def test_minirocket_is_reproducible():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(120, 48, 2)).cumsum(1).astype(np.float32)
    T = np.full(120, 47.0)
    y = (P[:, -1, 0] > 0).astype(int)
    cfg = {"minirocket_features": 1000, "L": 48}
    s1 = BlackBox("minirocket", cfg, 3).fit(P[:90], T[:90], y[:90], P[90:], T[90:], y[90:]).s(P, T)
    s2 = BlackBox("minirocket", cfg, 3).fit(P[:90], T[:90], y[:90], P[90:], T[90:], y[90:]).s(P, T)
    assert np.allclose(s1, s2)


def test_embeddings_and_segment_patch():
    from trajconcept.data.segments import bounds
    from trajconcept.explain.ace import rms_radius, segment_patch
    rng = np.random.default_rng(1)
    P = rng.normal(size=(80, 48, 2)).cumsum(1).astype(np.float32)
    T = np.full(80, 47.0)
    y = (P[:, -1, 0] > 0).astype(int)
    cfg = {"minirocket_features": 1000, "L": 48,
           "train": {"lr_grid": [1e-3], "wd": 1e-4, "batch": 32, "max_epochs": 2, "patience": 2, "min_epochs": 0,
                     "d_model": 8}}
    for kind in ("minirocket", "gru"):
        bb = BlackBox(kind, cfg, 0).fit(P[:60], T[:60], y[:60], P[60:], T[60:], y[60:])
        E = bb.embed(P[:5], T[:5])
        assert E.shape[0] == 5 and E.ndim == 2 and np.all(np.isfinite(E))
    patch = segment_patch(P[0], 3, bounds(48, 8))
    assert patch.shape == (48, 2) and np.allclose(patch[0], 0)
    assert abs(rms_radius(patch) - rms_radius(P[0].astype(float))) < 1e-6


def test_concept_features_shape():
    from trajconcept.evaluation.concepts import concept_features, templates_from_segments
    from trajconcept.data.segments import bounds
    P, _ = toy_trajectories(8)
    b = bounds(48, 8)
    A = np.arange(4)
    B = np.arange(4, 8)
    taus = {9: templates_from_segments(P, A, B, np.full(4, 2), np.full(4, 5), b, 9)}
    c = concept_features(P, taus)
    assert c.shape == (8, 2) and np.all(np.isfinite(c))
    c = concept_features(P, taus, ("contrast", "pca"), True)
    assert c.shape == (8, 8) and np.all(np.isfinite(c))


def test_ace_runs_and_local_importance():
    from trajconcept.explain.ace import ace, cover_matrix, straighten_runs
    from trajconcept.data.segments import straighten
    P, T = toy_trajectories(12)
    J = 8
    removed = cover_matrix(J)[2]
    assert np.allclose(straighten_runs(P[0], removed, bounds(48, 2 * J)), straighten(P[0].astype(float), 2, bounds(48, J)))

    class FakeBox:
        def embed(self, X, T):
            X = np.asarray(X, float)
            return np.stack([np.abs(np.diff(X, 2, axis=1)).sum((1, 2)), X[:, -1, 0], X[:, -1, 1]], 1)

    scorer = SegmentScorer()
    idx = np.arange(6)
    acfg = {"n_pool": 6, "n_concepts": 4, "min_frac": 0.05}
    imps, cost = ace(FakeBox(), scorer, P, T, idx, np.arange(6, 12), J, 48, acfg, 0,
                     {"ace": (4, "local"), "ace_global": (4, "global")})
    for name in ("ace", "ace_global"):
        assert imps[name].shape == (6, J) and np.all(np.isfinite(imps[name])) and cost[name] > 0
    M = np.abs(imps["ace"])
    assert np.all(M[:, 2] >= np.median(M, 1)) and np.all(M.sum(1) > 0)
