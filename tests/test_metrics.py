import itertools

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from trajconcept.data.segments import bounds
from trajconcept.evaluation import stats
from trajconcept.evaluation.faithfulness import fidelity_suite
from trajconcept.evaluation.localization import average_precision, bh_auc_one, expected_random_ap, localization_suite


class Bank:
    def __init__(self, segs):
        self.segs = segs


class ZeroMhat:
    def predict(self, H):
        return 0.3 * H[:, 0]


class CurvatureScorer:
    tier = "B1"

    def __init__(self):
        self.mhat = ZeroMhat()
        self.calls = 0

    def s(self, P, T):
        self.calls += len(P)
        d = np.diff(P, axis=1)
        return 5 * np.abs(np.diff(d, axis=1)).sum(-1)[:, :12].sum(1) + 1.0

    def st_H(self, P, T):
        from trajconcept.data.vocabulary import compute_H
        s = self.s(P, T)
        H, _ = compute_H(P, T, self.tier)
        return s - self.mhat.predict(H), s, H

    def st(self, P, T):
        st, s, _ = self.st_H(P, T)
        return st, s


def test_ap_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(500):
        g = rng.random(8) < 0.4
        if not g.any():
            continue
        r = rng.random(8)
        assert abs(average_precision(g[np.argsort(-r)]) - average_precision_score(g, r)) < 1e-12


def test_random_ap_exact():
    for J in (6, 8, 12):
        for k in range(1, J):
            vals = []
            for pos in itertools.combinations(range(J), k):
                f = np.zeros(J, bool)
                f[list(pos)] = True
                vals.append(average_precision(f))
            assert abs(np.mean(vals) - expected_random_ap(k, J)) < 1e-12


def test_bh_auc_is_auroc():
    rng = np.random.default_rng(1)
    for _ in range(500):
        gn = rng.random(8) < 0.3
        gh = rng.random(8) < 0.3
        r = np.round(rng.random(8), 1)
        v = bh_auc_one(r, gn, gh)
        if v is None:
            continue
        on = gn & ~gh
        oh = gh & ~gn
        y = np.r_[np.ones(on.sum()), np.zeros(oh.sum())]
        assert abs(v - roc_auc_score(y, np.r_[r[on], r[oh]])) < 1e-12


def test_localization_perfect_and_reversed():
    J, L, n = 8, 48, 4
    b = bounds(L, J)
    win_new = np.tile([b[2] + 1, b[3] - 1], (n, 1))
    win_H = np.tile([b[5] + 1, b[6] - 1], (n, 1))
    E_new = np.zeros((n, L))
    E_new[:, b[2] + 1:b[3]] = 1.0
    data = {"win_new": win_new, "win_H": win_H, "E_new": E_new}
    good = np.zeros((n, J))
    good[:, 2] = 1.0
    bad = np.zeros((n, J))
    bad[:, 5] = 1.0
    out = localization_suite({"good": good, "bad": bad}, data, np.arange(n), J, L, seed=0)
    assert out["good"]["AUPRC_new"] == 1.0 and out["good"]["BH_AUC"] == 1.0 and out["good"]["RMA_new"] == 1.0
    assert out["good"]["RMA_H"] == 0.0 and abs(out["good"]["AUPRC_norm"] - 1.0) < 1e-9
    assert out["bad"]["BH_AUC"] == 0.0 and out["bad"]["RMA_new"] == 0.0


def test_oracle_bounds_and_chance():
    rng = np.random.default_rng(2)
    n, L, J = 6, 48, 8
    P = rng.standard_normal((n, L, 2)).cumsum(1).astype(np.float32)
    T = np.ones(n)
    bank = Bank([rng.standard_normal((7, 2)).cumsum(0) for _ in range(20)])
    imps = {"good": np.tile(np.r_[np.ones(2), np.zeros(6)], (n, 1)) + 1e-3 * rng.random((n, J)),
            "bad": np.tile(np.r_[np.zeros(6), np.ones(2)], (n, 1)) + 1e-3 * rng.random((n, J))}
    fid = {"K": 3, "noise_sd": 0.10, "draws": 2}
    out = fidelity_suite(imps, CurvatureScorer(), P, T, np.arange(n), bank, J, L, fid, seed=0)
    o = out["_oracle"]
    for m in ("good", "bad", "random"):
        assert out[m]["AOPC_comp"] <= o["oracle_comp"] + 1e-9
        assert out[m]["AOPC_comp_resid"] <= o["oracle_compR"] + 1e-9
    assert out["good"]["compR_straighten"] > out["bad"]["compR_straighten"]
    assert o["chance_compR"] <= o["oracle_compR"]


def test_ties_give_half():
    m = 4000
    W = stats.wins(np.zeros(m), np.zeros(m), seed=1)
    assert abs(W / m - 0.5) < 0.03


def test_clopper_pearson_and_holm():
    lo, hi = stats.cp_interval(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    assert abs(stats.p_binom_ge(10, 10, 0.5) - 0.5 ** 10) < 1e-12
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
