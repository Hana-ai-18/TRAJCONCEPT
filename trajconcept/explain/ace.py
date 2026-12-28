import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..data.segments import bounds, resample_curve, straighten_mask


def rms_radius(X):
    return float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))


def segment_patch(P_i, j, b):
    seg = resample_curve(np.asarray(P_i[b[j]:b[j + 1] + 1], float), len(P_i))
    seg = seg - seg[0]
    scale = rms_radius(np.asarray(P_i, float)) / max(rms_radius(seg), 1e-9)
    return seg * scale


def segment_embeddings(bb, P, T, idx, J, L):
    b = bounds(L, J)
    X = []
    for i in idx:
        for j in range(J):
            X.append(segment_patch(P[i], j, b))
    E = bb.embed(np.stack(X), np.repeat(T[idx], J))
    return E.reshape(len(idx), J, -1)


class ConceptSpace:
    def __init__(self, embeddings, n_concepts, seed, max_dim=64):
        flat = embeddings.reshape(-1, embeddings.shape[-1])
        self.scaler = StandardScaler().fit(flat)
        Z = self.scaler.transform(flat)
        self.pca = None
        if Z.shape[1] > max_dim:
            self.pca = PCA(n_components=max_dim, random_state=seed).fit(Z)
            Z = self.pca.transform(Z)
        k = min(n_concepts, len(Z))
        self.kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)

    def assign(self, embeddings):
        n, J, d = embeddings.shape
        Z = self.scaler.transform(embeddings.reshape(-1, d))
        if self.pca is not None:
            Z = self.pca.transform(Z)
        return self.kmeans.predict(Z).reshape(n, J)


def concept_importance(scorer, P, T, idx, labels, n_concepts, J, L):
    b = bounds(L, J)
    s0 = scorer.s(P[idx], T[idx])
    X = []
    who = []
    for k, i in enumerate(idx):
        for c in np.unique(labels[k]):
            X.append(straighten_mask(P[i], labels[k] != c, b))
            who.append((k, c))
    s1 = scorer.s(np.stack(X), np.array([T[idx[k]] for k, _ in who]))
    total = np.zeros(n_concepts)
    count = np.zeros(n_concepts)
    for q, (k, c) in enumerate(who):
        total[c] += s0[k] - s1[q]
        count[c] += 1
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)


def ace(bb, scorer, P, T, idx, donors, J, L, acfg, seed):
    rng = np.random.default_rng(seed)
    pool = np.sort(rng.choice(donors, size=min(acfg["n_pool"], len(donors)), replace=False))
    pool_embeddings = segment_embeddings(bb, P, T, pool, J, L)
    space = ConceptSpace(pool_embeddings, acfg["n_concepts"], seed)
    k = space.kmeans.n_clusters
    importance = concept_importance(scorer, P, T, pool, space.assign(pool_embeddings), k, J, L)
    labels = space.assign(segment_embeddings(bb, P, T, idx, J, L))
    embed_calls = (len(pool) + len(idx)) * J
    return importance[labels], embed_calls
