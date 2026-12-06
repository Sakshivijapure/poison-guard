import sys
sys.path.append("src")
import numpy as np
from sklearn.metrics import roc_auc_score
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train
from detectors import backdoor_scores
from combine import combine

AGREE_MAX = 0.1   # change after you see the printed agreements

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

# trusted reference model: small, clean, never saw poison
ref_model = train(make_model(seed=123), X[:5000], y[:5000], epochs=5)

d = np.load("scores.npz")
ls, os_ = d["ls"], d["os"]
bs = backdoor_scores(Xp, yp, ref_model, agree_max=AGREE_MAX)

def report(name, s):
    k = int(is_poison.sum())
    top = np.argsort(-s)[:k]
    line = f"{name:9s} AUC {roc_auc_score(is_poison, s):.3f} | precision@{k} {is_poison[top].mean():.3f}"
    for t in ["label_flip", "backdoor", "outlier"]:
        sel = (kind == t) | (kind == "clean")
        line += f" | {t} {roc_auc_score(kind[sel] == t, s[sel]):.3f}"
    print(line)

print()
report("backdoor", bs)
report("MAX", combine(ls, os_, bs, "max"))