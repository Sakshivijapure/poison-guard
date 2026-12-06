import sys
sys.path.append("src")
from data_loader import load_fashion_mnist
from attacks import poison_dataset
from model import make_model, train, accuracy, attack_success_rate

X, y, Xt, yt = load_fashion_mnist()

clean_model = train(make_model(), X, y)
print("\nCLEAN model")
print("  test accuracy:", accuracy(clean_model, Xt, yt))
print("  attack success rate:", attack_success_rate(clean_model, Xt, yt))

Xp, yp, is_poison, kind = poison_dataset(X, y)
poisoned_model = train(make_model(), Xp, yp)
print("\nPOISONED model")
print("  test accuracy:", accuracy(poisoned_model, Xt, yt))
print("  attack success rate:", attack_success_rate(poisoned_model, Xt, yt))