import json
import logging
import os
import time

import numpy as np

from ..config import DATA_DIR

log = logging.getLogger(__name__)


def pactus_config():
    from pactus import config as pcfg
    pcfg.DS_DIR = os.path.join(DATA_DIR, "{0}")
    pcfg.DOWNLOAD_TIMEOUT_SECONDS = max(getattr(pcfg, "DOWNLOAD_TIMEOUT_SECONDS", 60), 120)
    return pcfg


def dataset_dir(name):
    return os.path.join(DATA_DIR, name)


def json_path(name):
    return os.path.join(dataset_dir(name), name + ".json")


def download(name, retries=6):
    pactus_config()
    from pactus import Dataset
    if os.path.exists(json_path(name)):
        return
    last = None
    for k in range(retries):
        try:
            Dataset.get(name)
            return
        except Exception as e:
            last = e
            if os.path.exists(json_path(name)):
                return
            wait = 10 * (k + 1)
            log.warning("download %s failed (%r), retry in %ds", name, e, wait)
            time.sleep(wait)
    raise RuntimeError("cannot download %s: %r" % (name, last))


def resample(r, t, L):
    r = np.asarray(r, dtype=np.float64)[:, :2]
    if t is None:
        t = np.arange(len(r), dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if len(t) != len(r) or not np.all(np.isfinite(t)):
        t = np.arange(len(r), dtype=np.float64)
    keep = np.concatenate([[True], np.diff(t) > 0])
    r = r[keep]
    t = t[keep]
    ok = np.all(np.isfinite(r), axis=1)
    r = r[ok]
    t = t[ok]
    if len(r) < 2:
        return None, None
    duration = float(t[-1] - t[0])
    grid = np.linspace(t[0], t[-1], L)
    P = np.stack([np.interp(grid, t, r[:, 0]), np.interp(grid, t, r[:, 1])], axis=1)
    return P, duration


def normalize(P, mode):
    P = P - P[..., :1, :]
    if mode == "rms":
        c = P.mean(axis=-2, keepdims=True)
        rms = np.sqrt(((P - c) ** 2).sum(-1).mean(-1))[..., None, None]
        P = P / np.maximum(rms, 1e-8)
    return P


def iter_pactus(name):
    pactus_config()
    from pactus import Dataset
    download(name)
    ds = Dataset.from_file(json_path(name), name)
    for tr, lab in zip(ds.trajs, ds.labels):
        yield tr.r, tr.t, str(lab)


def iter_geolife():
    download("geolife")
    with open(json_path("geolife"), encoding="utf-8") as fh:
        d = json.load(fh)
    for tr, lab in zip(d["trajs"], d["labels"]):
        ax = np.asarray(tr["axes"], float)
        t = np.asarray(tr.get("t", np.arange(ax.shape[1])), float)
        lon = ax[0]
        lat = ax[1]
        lat0 = np.deg2rad(lat[0])
        x = (lon - lon[0]) * 111.320 * np.cos(lat0)
        y = (lat - lat[0]) * 110.574
        yield np.stack([x, y], 1), t, str(lab)


def resampled(name, cfg):
    L = cfg["L"]
    cache = os.path.join(dataset_dir(name), "resampled_L%d_min%d.npz" % (L, cfg["min_points"]))
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        return z["P"], z["T"], z["label"]
    source = iter_geolife() if name == "geolife" else iter_pactus(name)
    Ps, Ts, ys = [], [], []
    for r, t, lab in source:
        if len(r) < cfg["min_points"]:
            continue
        P, T = resample(r, t, L)
        if P is None or T <= 0:
            continue
        Ps.append(P)
        Ts.append(T)
        ys.append(lab)
    P = np.stack(Ps)
    T = np.asarray(Ts, np.float64)
    y = np.asarray(ys)
    tmp = cache + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, P=P, T=T, label=y)
    os.replace(tmp, cache)
    return P, T, y


def load_dataset(name, cfg):
    P, T, labels = resampled(name, cfg)
    P = normalize(P, cfg["scale"].get(name, "rms")).astype(np.float32)
    data = {"name": name, "P": P, "T": T, "label": labels, "groups": np.arange(len(P))}
    log.info("loaded %s: %d trajectories, %d classes", name, len(P), len(set(labels)))
    return data


def make_binary(data, pair, max_n, seed):
    lab = data["label"]
    idx = np.where((lab == pair[0]) | (lab == pair[1]))[0]
    rng = np.random.default_rng(seed)
    if len(idx) > max_n:
        keep = []
        for c in pair:
            ic = idx[lab[idx] == c]
            k = int(round(max_n * len(ic) / len(idx)))
            keep.append(rng.choice(ic, size=k, replace=False))
        idx = np.sort(np.concatenate(keep))
    out = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(lab):
            out[key] = value[idx]
        else:
            out[key] = value
    out["y"] = (lab[idx] == pair[1]).astype(np.int64)
    out["pair"] = list(pair)
    return out
