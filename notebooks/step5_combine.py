import os
import sys
sys.path.append("src")
import numpy as np
from sklearn.metrics import roc_auc_score
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from detectors import label_error_scores, outlier_scores, backdoor_scores
from combine import combine

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

# Detectors are slow, so save their scores and reuse them next time
if os.path.exists("scores.npz"):
    d = np.load("scores.npz")
    ls, os_, bs = d["ls"], d["os"], d["bs"]
else:
    ls = label_error_scores(Xp, yp)
    os_ = outlier_scores(Xp)
    bs = backdoor_scores(Xp, yp)
    np.savez("scores.npz", ls=ls, os=os_, bs=bs)

def report(name, s):
    k = int(is_poison.sum())
    top = np.argsort(-s)[:k]
    precision = is_poison[top].mean()
    line = f"{name:9s} overall AUC {roc_auc_score(is_poison, s):.3f} | precision@{k} {precision:.3f}"
    for t in ["label_flip", "backdoor", "outlier"]:
        sel = (kind == t) | (kind == "clean")
        line += f" | {t} {roc_auc_score(kind[sel] == t, s[sel]):.3f}"
    print(line)

report("label", ls)
report("outlier", os_)
report("backdoor", bs)
report("MAX", combine(ls, os_, bs, "max"))
report("MEAN", combine(ls, os_, bs, "mean"))