import numpy as np


def stable(values, digits=4):
    v = np.asarray(values, float)
    scale = np.abs(v).max(axis=-1, keepdims=True)
    scale = np.where(scale > 0, scale, 1.0)
    return np.round(v / scale, digits)


def rank_desc(values, tieb):
    return np.argsort(-(stable(values) + 1e-9 * tieb[:len(values)]), axis=1)
