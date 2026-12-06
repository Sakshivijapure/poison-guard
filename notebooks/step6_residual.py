import sys
sys.path.append("src")
import numpy as np
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train, accuracy, attack_success_rate

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

for name, drop in [
    ("drop ALL backdoor", kind == "backdoor"),
    ("drop ALL poison", is_poison),
]:
    keep = ~drop
    m = train(make_model(), Xp[keep], yp[keep])
    print(f"{name}: accuracy {accuracy(m, Xt, yt):.4f} | ASR {attack_success_rate(m, Xt, yt):.4f}")