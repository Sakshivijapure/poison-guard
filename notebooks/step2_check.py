import sys
sys.path.append("src")
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_fashion_mnist
from attacks import poison_dataset

X, y, Xt, yt = load_fashion_mnist()
Xp, yp, is_poison, kind = poison_dataset(X, y)

fig, axes = plt.subplots(3, 6, figsize=(10, 5))
for row, k in enumerate(["label_flip", "backdoor", "outlier"]):
    idx = np.where(kind == k)[0][:6]
    for ax, i in zip(axes[row], idx):
        ax.imshow(Xp[i], cmap="gray")
        ax.set_title(f"{k}\nlabel={yp[i]}", fontsize=8)
        ax.axis("off")
plt.tight_layout()
plt.savefig("poison_examples.png")
plt.show()