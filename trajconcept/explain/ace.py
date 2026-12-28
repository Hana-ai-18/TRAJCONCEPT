import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..data.segments import bounds, resample_curve


def rms_radius(X):
    return float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))


def segment_patch(P_i, j, b):
    seg = resample_curve(np.asarray(P_i[b[j]:b[j + 1] + 1], float), len(P_i))
    seg = seg - seg[0]
    scale = rms_radius(np.asarray(P_i, float)) / max(rms_radius(seg), 1e-9)
    return seg * scale


def cover_matrix(J):
    C = np.zeros((3 * J, 2 * J), bool)
    for j in range(J):
        C[j, 2 * j] = True
        C[j, 2 * j + 1] = True
    for q in range(2 * J):
        C[J + q, q] = True
    return C


def patch_embeddings(bb, P, T, idx, J, L):
    coarse = bounds(L, J)
    fine = bounds(L, 2 * J)
    X = []
    for i in idx:
        for j in range(J):
            X.append(segment_patch(P[i], j, coarse))
        for q in range(2 * J):
            X.append(segment_patch(P[i], q, fine))
    E = bb.embed(np.stack(X), np.repeat(T[idx], 3 * J))
    return E.reshape(len(idx), 3 * J, -1)


class ConceptSpace:
    def __init__(self, embeddings, n_concepts, seed, min_frac, max_dim=64):
        n, m, d = embeddings.shape
        flat = embeddings.reshape(-1, d)
        self.scaler = StandardScaler().fit(flat)
        Z = self.scaler.transform(flat)
        self.pca = None
        if Z.shape[1] > max_dim:
            self.pca = PCA(n_components=max_dim, random_state=seed).fit(Z)
            Z = self.pca.transform(Z)
        k = min(n_concepts, len(Z))
        self.kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        labels = self.kmeans.labels_.reshape(n, m)
        present = np.array([(labels == c).any(1).sum() for c in range(k)])
        self.keep = present >= max(2, int(np.ceil(min_frac * n)))
        self.n_concepts = k

    def assign(self, embeddings):
        n, m, d = embeddings.shape
        Z = self.scaler.transform(embeddings.reshape(-1, d))
        if self.pca is not None:
            Z = self.pca.transform(Z)
        labels = self.kmeans.predict(Z).reshape(n, m)
        return np.where(self.keep[labels], labels, -1)


def straighten_runs(P, removed, b):
    out = np.array(P, float, copy=True)
    q = 0
    while q < len(removed):
        if not removed[q]:
            q += 1
            continue
        r = q
        while r + 1 < len(removed) and removed[r + 1]:
            r += 1
        i0 = b[q]
        i1 = b[r + 1]
        u = np.linspace(0.0, 1.0, i1 - i0 + 1)[:, None]
        out[i0:i1 + 1] = P[i0] + u * (P[i1] - P[i0])
        q = r + 1
    return out


def concept_masks(labels, cover):
    out = []
    for k in range(len(labels)):
        for c in np.unique(labels[k]):
            if c >= 0:
                out.append((k, int(c), cover[labels[k] == c].any(0)))
    return out


def concept_deltas(scorer, P, T, idx, masks, L, J):
    if not masks:
        return np.zeros(0)
    fine = bounds(L, 2 * J)
    s0 = scorer.s(P[idx], T[idx])
    X = np.stack([straighten_runs(P[idx[k]], removed, fine) for k, _, removed in masks])
    rows = np.array([k for k, _, _ in masks])
    s1 = scorer.s(X, T[idx][rows])
    return s0[rows] - s1


def to_segments(masks, values, n, J):
    M = np.zeros((n, J))
    for (k, _, removed), v in zip(masks, values):
        M[k] += v * removed.reshape(J, 2).sum(1) / removed.sum()
    return M


def ace(bb, scorer, P, T, idx, donors, J, L, acfg, seed, variants):
    rng = np.random.default_rng(seed)
    pool = np.sort(rng.choice(donors, size=min(acfg["n_pool"], len(donors)), replace=False))
    cover = cover_matrix(J)
    pool_E = patch_embeddings(bb, P, T, pool, J, L)
    idx_E = patch_embeddings(bb, P, T, idx, J, L)
    embed_calls = (len(pool) + len(idx)) * 3 * J
    imps = {}
    cost = {}
    for name, (n_concepts, mode) in variants.items():
        space = ConceptSpace(pool_E, n_concepts, seed, acfg["min_frac"])
        masks = concept_masks(space.assign(idx_E), cover)
        c0 = scorer.calls
        if mode == "local":
            values = concept_deltas(scorer, P, T, idx, masks, L, J)
        else:
            pool_masks = concept_masks(space.assign(pool_E), cover)
            pool_values = concept_deltas(scorer, P, T, pool, pool_masks, L, J)
            total = np.zeros(space.n_concepts)
            count = np.zeros(space.n_concepts)
            for (_, c, _), v in zip(pool_masks, pool_values):
                total[c] += v
                count[c] += 1
            mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)
            values = np.array([mean[c] for _, c, _ in masks])
        imps[name] = to_segments(masks, values, len(idx), J)
        cost[name] = scorer.calls - c0 + embed_calls
    return imps, cost
