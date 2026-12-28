import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .blackbox import fit_temperature


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def make_classifier(kind, seed):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                              validation_fraction=0.15, n_iter_no_change=20, random_state=seed)
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance"))
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                                                             early_stopping=True, max_iter=500, random_state=seed))
    raise ValueError(kind)


class HClassifier:
    def __init__(self, kind, seed):
        self.kind = kind
        self.m = make_classifier(kind, seed)
        self.temp = 1.0

    def proba(self, H):
        p = self.m.predict_proba(H)[:, 1]
        if self.kind == "knn":
            p = 0.98 * p + 0.01
        return p

    def fit(self, H, y, H_val, y_val):
        self.m.fit(H, y)
        self.temp = fit_temperature(logit(self.proba(H_val)), y_val)
        return self

    def s(self, H):
        return logit(self.proba(H)) / self.temp


def make_regressor(seed):
    return HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=30, random_state=seed)


MHAT_VARIANTS = {"ridge": ("ridge", 1.0), "shallow": ("shallow", 1.0), "c25": ("hgb", 0.25), "c10": ("hgb", 0.10)}


def make_mhat_model(kind, seed):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "shallow":
        return HistGradientBoostingRegressor(max_iter=50, max_depth=2, learning_rate=0.1, random_state=seed)
    return make_regressor(seed)


def fit_mhat(H_C, s_C, seed, kind="hgb", frac=1.0):
    if frac < 1.0:
        k = min(len(s_C), max(50, int(round(frac * len(s_C)))))
        sel = np.sort(np.random.default_rng(seed + 31).choice(len(s_C), size=k, replace=False))
        H_C = H_C[sel]
        s_C = s_C[sel]
    pred = cross_val_predict(make_mhat_model(kind, seed), H_C, s_C, cv=KFold(5, shuffle=True, random_state=seed))
    r2 = 1 - np.mean((s_C - pred) ** 2) / max(np.var(s_C), 1e-12)
    return make_mhat_model(kind, seed).fit(H_C, s_C), float(r2)


def fit_mhat_variant(H_C, s_C, seed, name):
    kind, frac = MHAT_VARIANTS[name]
    return fit_mhat(H_C, s_C, seed, kind, frac)


def fit_leak_model(H, s, train, test, seed):
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=1,
                              random_state=seed + 41)
    m.fit(H[train], s[train])
    pred = m.predict(H[test])
    r2 = 1 - np.mean((s[test] - pred) ** 2) / max(np.var(s[test]), 1e-12)
    return m, {"R2_on_C": float(r2), "fit_on": "T"}


def loglik_binary(s, y):
    return -(np.logaddexp(0, s) - y * s)


class SmoothedMhat:
    def __init__(self, mhat, H_ref, sigma, K, seed=0):
        self.mhat = mhat
        self.sigma = sigma
        self.K = K
        q1, q3 = np.quantile(H_ref, [0.25, 0.75], axis=0)
        self.scale = np.maximum((q3 - q1) / 1.349, 1e-6)
        self.eps = np.random.default_rng(seed).standard_normal((K, H_ref.shape[1]))

    def predict(self, H):
        H = np.asarray(H, float)
        acc = np.zeros(len(H))
        for e in self.eps:
            acc += self.mhat.predict(H + self.sigma * self.scale * e)
        return acc / self.K
