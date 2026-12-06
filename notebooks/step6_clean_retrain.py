import sys
sys.path.append("src")
import numpy as np
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train, accuracy, attack_success_rate
from detectors import backdoor_scores
from combine import combine
from clean import remove_flagged

REMOVE_FRAC = 0.10
AGREE_MAX = 0.1

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

# risk score from Step 5 (reuse slow label + outlier scores)
ref_model = train(make_model(seed=123), X[:5000], y[:5000], epochs=5)
d = np.load("scores.npz")
bs = backdoor_scores(Xp, yp, ref_model, agree_max=AGREE_MAX)
risk = combine(d["ls"], d["os"], bs, "max")

# clean
Xc, yc, keep = remove_flagged(Xp, yp, risk, REMOVE_FRAC)
removed = ~keep
print("\nRemoved:", removed.sum())
for t in ["label_flip", "backdoor", "outlier", "clean"]:
    total = (kind == t).sum()
    gone = (removed & (kind == t)).sum()
    print(f"  {t:10s}: removed {gone} of {total} ({gone / total:.1%})")

# retrain on cleaned data
print("\nRetraining on cleaned data...")
clean_data_model = train(make_model(), Xc, yc)
print("\nCLEANED model")
print("  test accuracy:", accuracy(clean_data_model, Xt, yt))
print("  attack success rate:", attack_success_rate(clean_data_model, Xt, yt))