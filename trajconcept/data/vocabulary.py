import numpy as np

EPS = 1e-8

B1_NAMES = ["speed_mean", "speed_cv", "straightness", "log_tortuosity", "turn_abs_mean", "turn_ac1",
            "sharp_turns_per_len", "curv_max"]


def turning_angles(d):
    a = d[:, :-1]
    b = d[:, 1:]
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = (a * b).sum(-1)
    return np.arctan2(cross, dot + EPS)


def row_corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1) + EPS)


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + EPS)


def base_features(P, T):
    P = np.asarray(P, np.float64)
    T = np.asarray(T, np.float64)
    n, L, _ = P.shape
    d = np.diff(P, axis=1)
    step = np.linalg.norm(d, axis=-1)
    dt = np.maximum(T, EPS) / (L - 1)
    speed = step / dt[:, None]
    path = step.sum(1)
    net = P[:, -1] - P[:, 0]
    net_d = np.linalg.norm(net, axis=1)
    turn = turning_angles(d)
    aturn = np.abs(turn)
    mid_step = 0.5 * (step[:, :-1] + step[:, 1:])
    curv = aturn / (mid_step + EPS)
    centre = P.mean(1)
    rg = np.sqrt(((P - centre[:, None]) ** 2).sum(-1).mean(1))
    width = P[..., 0].max(1) - P[..., 0].min(1)
    height = P[..., 1].max(1) - P[..., 1].min(1)
    k = min(3, L - 1)
    start_dir = unit(P[:, k] - P[:, 0])
    end_dir = unit(P[:, -1] - P[:, -1 - k])
    mean_speed = speed.mean(1)
    F = {
        "speed_mean": mean_speed,
        "speed_cv": speed.std(1) / (mean_speed + EPS),
        "straightness": net_d / (path + EPS),
        "log_tortuosity": np.log((path + EPS) / (net_d + EPS)),
        "turn_abs_mean": aturn.mean(1),
        "turn_ac1": row_corr(turn[:, :-1], turn[:, 1:]),
        "sharp_turns_per_len": (aturn > np.pi / 4).sum(1) / (path + EPS),
        "curv_max": curv.max(1),
        "path_len": path,
        "net_disp": net_d,
        "speed_std": speed.std(1),
        "speed_max": speed.max(1),
        "speed_q25": np.quantile(speed, 0.25, axis=1),
        "speed_q50": np.quantile(speed, 0.50, axis=1),
        "speed_q75": np.quantile(speed, 0.75, axis=1),
        "accel_abs_mean": np.abs(np.diff(speed, axis=1)).mean(1) / dt,
        "turn_std": turn.std(1),
        "turn_net": turn.sum(1),
        "turn_total_abs": aturn.sum(1),
        "curv_mean": curv.mean(1),
        "bbox_w": width,
        "bbox_h": height,
        "bbox_log_aspect": np.log((width + EPS) / (height + EPS)),
        "radius_gyration": rg,
        "centroid_x": centre[:, 0] - P[:, 0, 0],
        "centroid_y": centre[:, 1] - P[:, 0, 1],
        "end_x": net[:, 0],
        "end_y": net[:, 1],
        "start_dir_cos": start_dir[:, 0],
        "start_dir_sin": start_dir[:, 1],
        "end_dir_cos": end_dir[:, 0],
        "end_dir_sin": end_dir[:, 1],
        "log_duration": np.log(np.maximum(T, EPS)),
    }
    return F


ORACLE_W_WIGGLE = 8
ORACLE_W_SPEED = 12
B2M_DROP = ("curv_max", "curv_mean")


def windows(P, w):
    L = P.shape[1]
    idx = np.arange(L - w)[:, None] + np.arange(w + 1)[None, :]
    return P[:, idx]


def wiggle_scores(P, w=ORACLE_W_WIGGLE):
    Q = windows(np.asarray(P, np.float64), w)
    chord = Q[:, :, -1] - Q[:, :, 0]
    u = chord / (np.linalg.norm(chord, axis=-1, keepdims=True) + EPS)
    normal = np.stack([-u[..., 1], u[..., 0]], -1)
    dev = ((Q - Q[:, :, :1]) * normal[:, :, None, :]).sum(-1)
    template = np.sin(2 * np.pi * np.arange(w + 1) / w)
    return dev @ template / (template @ template)


def speed_scores(P, w=ORACLE_W_SPEED):
    Q = windows(np.asarray(P, np.float64), w)
    step = np.linalg.norm(np.diff(Q, axis=2), axis=-1)
    cum = np.concatenate([np.zeros(step.shape[:2] + (1,)), np.cumsum(step, -1)], -1)
    progress = cum / (cum[..., -1:] + EPS) - np.arange(w + 1) / w
    template = 1 - np.cos(2 * np.pi * np.arange(w + 1) / w)
    return progress @ template / (template @ template)


def signed_at_max(S):
    k = np.argmax(np.abs(S), axis=1)
    return S[np.arange(len(S)), k], k


def oracle_features(P):
    ws = wiggle_scores(P)
    first, k1 = signed_at_max(ws)
    rest = ws.copy()
    near = np.abs(np.arange(rest.shape[1])[None, :] - k1[:, None]) <= ORACLE_W_WIGGLE
    rest[near] = 0.0
    second, _ = signed_at_max(rest)
    speed, _ = signed_at_max(speed_scores(P))
    return {"oracle_wiggle_chir": first, "oracle_speed_chir": speed, "oracle_wiggle_xor": first * second}


def compute_H(P, T, tier="B2"):
    F = base_features(P, T)
    if tier == "B1":
        names = list(B1_NAMES)
    elif tier == "B2":
        names = list(F.keys())
    elif tier == "B2m":
        names = [k for k in F.keys() if k not in B2M_DROP]
    elif tier == "B2o":
        F.update(oracle_features(P))
        names = list(F.keys())
    else:
        raise ValueError(tier)
    H = np.stack([F[k] for k in names], axis=1)
    H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    return H.astype(np.float64), names
