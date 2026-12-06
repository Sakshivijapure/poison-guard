import sys
sys.path.append("src")
import numpy as np
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train, accuracy, attack_success_rate
from detectors import backdoor_scores
from combine import combine
from clean import remove_flagged

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

ref_model = train(make_model(seed=123), X[:5000], y[:5000], epochs=5)
d = np.load("scores.npz")
bs = backdoor_scores(Xp, yp, ref_model, agree_max=0.1)
risk = combine(d["ls"], d["os"], bs, "max")

_, _, keep = remove_flagged(Xp, yp, risk, 0.10)

print("\nSurvivors after the 10% cleaning:")
for t in ["backdoor", "label_flip", "outlier"]:
    print(f"  {t:10s}: {(keep & (kind == t)).sum()}")

experiments = [
    ("10% cleaning only", keep),
    ("+ drop surviving backdoor", keep & (kind != "backdoor")),
    ("+ drop surviving flips", keep & (kind != "label_flip")),
    ("+ drop surviving outliers", keep & (kind != "outlier")),
    ("+ drop all survivors", keep & ~is_poison),
]
print()
for name, k in experiments:
    m = train(make_model(), Xp[k], yp[k])
    print(f"{name:27s}: accuracy {accuracy(m, Xt, yt):.4f} | ASR {attack_success_rate(m, Xt, yt):.4f}")