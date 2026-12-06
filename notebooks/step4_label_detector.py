
import sys
sys.path.append("src")
import numpy as np
from sklearn.metrics import roc_auc_score
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from detectors import label_error_scores

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

scores = label_error_scores(Xp, yp)

print("\nAUC for each attack type (1.0 = perfect, 0.5 = random):")
for k in ["label_flip", "backdoor", "outlier"]:
    sel = (kind == k) | (kind == "clean")
    print(f"  {k:11s}: {roc_auc_score(kind[sel] == k, scores[sel]):.3f}")