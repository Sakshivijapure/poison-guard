import sys
sys.path.append("src")
import os
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train, accuracy, attack_success_rate
from detectors import label_error_scores, outlier_scores, backdoor_scores
from combine import combine
from clean import remove_flagged

REMOVE_FRAC = 0.10
AGREE_MAX = 0.1

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

# 1. baseline and poisoned models
print("\n[1/4] Training baseline and poisoned models")
clean_m = train(make_model(), X, y)
poisoned_m = train(make_model(), Xp, yp)

# 2. detection (slow scores are cached)
print("\n[2/4] Scoring samples")
ref_model = train(make_model(seed=123), X[:5000], y[:5000], epochs=5)
if os.path.exists("scores.npz"):
    d = np.load("scores.npz")
    ls, os_ = d["ls"], d["os"]
else:
    ls = label_error_scores(Xp, yp)
    os_ = outlier_scores(Xp)
    np.savez("scores.npz", ls=ls, os=os_)
bs = backdoor_scores(Xp, yp, ref_model, agree_max=AGREE_MAX)
risk = combine(ls, os_, bs, "max")

# 3. clean and retrain
print("\n[3/4] Cleaning and retraining")
Xc, yc, keep = remove_flagged(Xp, yp, risk, REMOVE_FRAC)
cleaned_m = train(make_model(), Xc, yc)

# 4. results
rows = [
    ("Clean (baseline)", clean_m),
    ("Poisoned", poisoned_m),
    ("Cleaned (ours)", cleaned_m),
]
print("\n[4/4] RESULTS")
print(f"{'model':18s} {'accuracy':>9s} {'ASR':>7s}")
names, accs, asrs = [], [], []
for name, m in rows:
    a, s = accuracy(m, Xt, yt), attack_success_rate(m, Xt, yt)
    names.append(name); accs.append(a); asrs.append(s)
    print(f"{name:18s} {a:9.4f} {s:7.4f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].bar(names, accs); ax[0].set_ylim(0.8, 0.9); ax[0].set_title("Clean test accuracy")
ax[1].bar(names, asrs); ax[1].set_title("Attack success rate (lower is better)")
for a in ax:
    a.tick_params(axis="x", labelrotation=15)
plt.tight_layout()
plt.savefig("results.png")
print("\nSaved results.png")