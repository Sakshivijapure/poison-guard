import sys
sys.path.append("src")
import numpy as np
from data_loader import load_fashion_mnist
from attacks import label_flip, backdoor
from model import make_model, train
from monitor import BatchGate

X, y, Xt, yt = load_fashion_mnist()
ref_model = train(make_model(seed=123), X[:5000], y[:5000], epochs=5)

gate = BatchGate(X[:20000])
from detectors import predict_proba
base = float((predict_proba(ref_model, X[20000:25000]).argmax(axis=1) != y[20000:25000]).mean())
print("baseline disagreement:", round(base, 4))

Xb0, yb0 = X[30000:32000], y[30000:32000]
batches = {
    "clean": (Xb0, yb0),
    "10% label flips": label_flip(Xb0, yb0, rate=0.10)[:2],
    "10% backdoor": backdoor(Xb0, yb0, rate=0.10)[:2],
    "3% backdoor": backdoor(Xb0, yb0, rate=0.03)[:2],
}
for name, (Xb, yb) in batches.items():
    print(f"{name:16s}: {gate.label_check(ref_model, Xb, yb, base)}")