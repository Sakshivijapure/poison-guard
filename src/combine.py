import numpy as np
from scipy.stats import rankdata


def normalize(scores):
    return (rankdata(scores) - 1) / (len(scores) - 1)


def combine(label_s, outlier_s, backdoor_s, method="max"):
    stack = np.vstack([normalize(label_s), normalize(outlier_s), normalize(backdoor_s)])
    if method == "max":
        return stack.max(axis=0)
    return stack.mean(axis=0)