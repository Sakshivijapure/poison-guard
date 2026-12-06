import sys
sys.path.append("src")
import numpy as np
import matplotlib.pyplot as plt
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

budgets = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20]
accs, asrs = [], []
for b in budgets:
    Xc, yc, keep = remove_flagged(Xp, yp, risk, b)
    m = train(make_model(), Xc, yc)
    accs.append(accuracy(m, Xt, yt))
    asrs.append(attack_success_rate(m, Xt, yt))
    print(f"budget {b:.0%}: accuracy {accs[-1]:.4f} | ASR {asrs[-1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(budgets, accs, marker="o"); ax[0].set_title("Test accuracy")
ax[1].plot(budgets, asrs, marker="o"); ax[1].set_title("Attack success rate")
for a in ax: a.set_xlabel("removal budget")
plt.tight_layout(); plt.savefig("budget_sweep.png"); plt.show()