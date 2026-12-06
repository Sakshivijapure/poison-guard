import sys
sys.path.append("src")
import numpy as np
from data_loader import load_fashion_mnist
from attacks import label_flip, backdoor, outlier_injection
from monitor import BatchGate

X, y, Xt, yt = load_fashion_mnist()
Xb0, yb0 = X[30000:32000], y[30000:32000]

batches = {
    "clean": Xb0,
    "10% outliers": outlier_injection(Xb0, yb0, rate=0.10)[0],
    "10% backdoor": backdoor(Xb0, yb0, rate=0.10)[0],
    "10% label flips": label_flip(Xb0, yb0, rate=0.10)[0],
}

for mode in ["forest", "recon"]:
    gate = BatchGate(X[:20000], mode=mode)
    gate.calibrate(X[20000:25000])
    print(f"\nmode = {mode}")
    for name, B in batches.items():
        print(f"  {name:16s}: {gate.check(B)}")