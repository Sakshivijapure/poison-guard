import numpy as np


def remove_flagged(X, y, risk, remove_frac=0.10):
    k = int(remove_frac * len(y))
    order = np.argsort(-risk)
    keep = np.ones(len(y), dtype=bool)
    keep[order[:k]] = False
    return X[keep], y[keep], keep