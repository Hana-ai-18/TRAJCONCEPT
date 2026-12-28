import numpy as np

from .loaders import normalize
from .vocabulary import base_features

WORLD_SEEDS = {"synth_W0": 101, "synth_W1": 202, "synth_W2": 303, "synth_W3": 404, "synth_W4": 505}


def local_frame(P, s, e):
    t = P[e] - P[s]
    n = np.linalg.norm(t)
    if n > 1e-8:
        t = t / n
    else:
        t = np.array([1.0, 0.0])
    return t, np.array([-t[1], t[0]])


def insert_wiggle(P, s, w, amp, chir):
    P = P.copy()
    _, normal = local_frame(P, s, s + w)
    k = np.arange(w + 1)
    P[s:s + w + 1] += (chir * amp * np.sin(2 * np.pi * k / w))[:, None] * normal[None, :]
    return P


def insert_loop(P, s, w, r):
    P = P.copy()
    tangent, normal = local_frame(P, s, s + w)
    th = 2 * np.pi * np.arange(w + 1) / w
    P[s:s + w + 1] += (r * np.sin(th))[:, None] * tangent[None, :] + (r * (1 - np.cos(th)))[:, None] * normal[None, :]
    return P


def insert_speed(P, s, w, a, chir):
    P = P.copy()
    Q = P[s:s + w + 1]
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 1e-9:
        return P
    k = np.arange(w + 1)
    u = (k + chir * a * (w / (2 * np.pi)) * (1 - np.cos(2 * np.pi * k / w))) / w
    target = u * cum[-1]
    P[s:s + w + 1] = np.stack([np.interp(target, cum, Q[:, 0]), np.interp(target, cum, Q[:, 1])], axis=1)
    return P


def sin_energy(win, L):
    e = np.zeros(L)
    s = int(win[0])
    t = int(win[1])
    if s >= 0 and t > s:
        k = np.arange(t - s + 1)
        e[s:t + 1] = np.abs(np.sin(2 * np.pi * k / (t - s)))
    return e


def place_windows(rng, L, widths, margin=2, tries=10000):
    for _ in range(tries):
        starts = [int(rng.integers(margin, L - w - margin)) for w in widths]
        ok = True
        for i in range(len(starts)):
            for j in range(i + 1, len(starts)):
                if not (starts[i] + widths[i] < starts[j] or starts[j] + widths[j] < starts[i]):
                    ok = False
        if ok:
            return starts
    raise RuntimeError("cannot place planted windows")


def place_wiggle_and_loop(rng, L, sc):
    while True:
        s_new = rng.integers(2, L - sc["w_new"] - 2)
        s_H = rng.integers(2, L - sc["w_H"] - 2)
        if s_new + sc["w_new"] < s_H or s_H + sc["w_H"] < s_new:
            return s_new, s_H


def curvature_logit(P, T, sc):
    F = base_features(P, T)
    h = np.log(F["curv_max"] + 1e-6)
    z = (h - np.median(h)) / (np.std(h) + 1e-12)
    return sc["k_H"] * z


def build_w012(P0, rng, sc, L):
    n = len(P0)
    loop = rng.random(n) < 0.5
    chir = np.where(rng.random(n) < 0.5, 1, -1)
    P = np.empty_like(P0)
    P_flip = np.empty_like(P0)
    win_new = np.zeros((n, 2), int)
    win_H = -np.ones((n, 2), int)
    for i in range(n):
        s_new, s_H = place_wiggle_and_loop(rng, L, sc)
        Q = insert_wiggle(P0[i], s_new, sc["w_new"], sc["amp_new"], chir[i])
        Qf = insert_wiggle(P0[i], s_new, sc["w_new"], sc["amp_new"], -chir[i])
        win_new[i] = (s_new, s_new + sc["w_new"])
        if loop[i]:
            Q = insert_loop(Q, s_H, sc["w_H"], sc["r_H"])
            Qf = insert_loop(Qf, s_H, sc["w_H"], sc["r_H"])
            win_H[i] = (s_H, s_H + sc["w_H"])
        P[i] = Q
        P_flip[i] = Qf
    E_new = np.stack([sin_energy(w, L) for w in win_new])
    return P, P_flip, {"win_new": win_new, "win_H": win_H, "chir": chir, "loop": loop, "E_new": E_new}, chir


def build_w3(P0, rng, sc, L):
    n = len(P0)
    loop = rng.random(n) < 0.5
    chir = np.where(rng.random(n) < 0.5, 1, -1)
    P = np.empty_like(P0)
    P_flip = np.empty_like(P0)
    win_new = np.zeros((n, 2), int)
    win_H = -np.ones((n, 2), int)
    w_s = sc["w_speed"]
    for i in range(n):
        s_new, s_H = place_windows(rng, L, [w_s, sc["w_H"]])
        Q = insert_speed(P0[i], s_new, w_s, sc["amp_speed"], chir[i])
        Qf = insert_speed(P0[i], s_new, w_s, sc["amp_speed"], -chir[i])
        win_new[i] = (s_new, s_new + w_s)
        if loop[i]:
            Q = insert_loop(Q, s_H, sc["w_H"], sc["r_H"])
            Qf = insert_loop(Qf, s_H, sc["w_H"], sc["r_H"])
            win_H[i] = (s_H, s_H + sc["w_H"])
        P[i] = Q
        P_flip[i] = Qf
    return P, P_flip, {"win_new": win_new, "win_H": win_H, "chir": chir, "loop": loop}, chir


def build_w4(P0, rng, sc, L):
    n = len(P0)
    loop = rng.random(n) < 0.5
    w1 = sc["w_new"]
    c1 = np.where(rng.random(n) < 0.5, 1, -1)
    c2 = np.where(rng.random(n) < 0.5, 1, -1)
    P = np.empty_like(P0)
    P_flip = np.empty_like(P0)
    win_new = np.zeros((n, 2), int)
    win_new2 = -np.ones((n, 2), int)
    win_H = -np.ones((n, 2), int)
    E_new = np.zeros((n, L))
    for i in range(n):
        while True:
            s1, s2, s_H = place_windows(rng, L, [w1, w1, sc["w_H"]])
            if abs(s1 - s2) >= w1 + sc["xor_min_gap"]:
                break
        if s2 < s1:
            s1, s2 = s2, s1
        Q = insert_wiggle(insert_wiggle(P0[i], s1, w1, sc["amp_new"], c1[i]), s2, w1, sc["amp_new"], c2[i])
        Qf = insert_wiggle(insert_wiggle(P0[i], s1, w1, sc["amp_new"], -c1[i]), s2, w1, sc["amp_new"], c2[i])
        win_new[i] = (s1, s1 + w1)
        win_new2[i] = (s2, s2 + w1)
        E_new[i] = sin_energy(win_new[i], L) + sin_energy(win_new2[i], L)
        if loop[i]:
            Q = insert_loop(Q, s_H, sc["w_H"], sc["r_H"])
            Qf = insert_loop(Qf, s_H, sc["w_H"], sc["r_H"])
            win_H[i] = (s_H, s_H + sc["w_H"])
        P[i] = Q
        P_flip[i] = Qf
    term = c1 * c2
    extra = {"win_new": win_new, "win_new2": win_new2, "win_H": win_H, "chir": term, "loop": loop, "E_new": E_new}
    return P, P_flip, extra, term


def make_world(base, world, cfg, name=None):
    sc = cfg["synth"]
    L = cfg["L"]
    rng = np.random.default_rng(WORLD_SEEDS[world])
    n = min(len(base["P"]), cfg["max_n"])
    pick = np.sort(rng.choice(len(base["P"]), size=n, replace=False))
    P0 = base["P"][pick].astype(np.float64)
    T = base["T"][pick]
    if world == "synth_W3":
        P, P_flip, extra, term = build_w3(P0, rng, sc, L)
    elif world == "synth_W4":
        P, P_flip, extra, term = build_w4(P0, rng, sc, L)
    else:
        P, P_flip, extra, term = build_w012(P0, rng, sc, L)
    P = normalize(P, "rms").astype(np.float32)
    P_flip = normalize(P_flip, "rms").astype(np.float32)
    if world == "synth_W3":
        extra["E_new"] = np.linalg.norm(P.astype(np.float64) - P_flip.astype(np.float64), axis=-1)
    k_new = np.log(sc["p_corr"] / (1 - sc["p_corr"]))
    if world == "synth_W0":
        logit = curvature_logit(P, T, sc)
    elif world == "synth_W1":
        logit = k_new * term
    else:
        logit = curvature_logit(P, T, sc) + k_new * term
    y = (rng.random(n) <1 / (1 + np.exp(-logit))).astype(np.int64)
    data = {"name": name or world, "world": world, "P": P, "T": T, "y": y, "groups": np.arange(n),
            "label": y.astype(str), "pair": ["0", "1"], "P_flip": P_flip, "bayes_logit": logit}
    data.update(extra)
    return data


def make_semi(base, world, cfg):
    P = normalize(base["P"].astype(np.float64), "rms").astype(np.float32)
    base_rms = dict(base)
    base_rms["P"] = P
    return make_world(base_rms, world, cfg, name="geo_" + world.split("_")[1])
