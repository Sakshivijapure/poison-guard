import numpy as np

def label_flip(X, y, rate=0.1, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    X, y = X.copy(), y.copy()
    n_poison = int(rate * len(y))
    idx = rng.choice(len(y), n_poison, replace=False)
    y[idx] = (y[idx] + rng.integers(1, num_classes, n_poison)) % num_classes
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    return X, y, mask

def backdoor(X, y, rate=0.05, target_class=0, trigger_size=3, seed=0):
    rng = np.random.default_rng(seed)
    X, y = X.copy(), y.copy()
    n_poison = int(rate * len(y))
    candidates = np.where(y != target_class)[0]
    idx = rng.choice(candidates, n_poison, replace=False)
    X[idx, -trigger_size:, -trigger_size:] = 1.0
    y[idx] = target_class
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    return X, y, mask


def add_trigger(X, trigger_size=3):
    X = X.copy()
    X[:, -trigger_size:, -trigger_size:] = 1.0
    return X

def outlier_injection(X, y, rate=0.02, num_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    n_poison = int(rate * len(y))
    X_out = rng.choice([0.0, 1.0], size=(n_poison, *X.shape[1:])).astype("float32")
    y_out = rng.integers(0, num_classes, n_poison).astype("int64")
    X_new = np.concatenate([X, X_out])
    y_new = np.concatenate([y, y_out])
    mask = np.zeros(len(y_new), dtype=bool)
    mask[len(y):] = True
    return X_new, y_new, mask

def poison_dataset(X, y, flip_rate=0.05, backdoor_rate=0.03, outlier_rate=0.02, seed=0):
    n = len(y)
    X1, y1, m1 = label_flip(X, y, flip_rate, seed=seed)
    X2, y2, m2 = backdoor(X1, y1, backdoor_rate, seed=seed + 1)
    X3, y3, m3 = outlier_injection(X2, y2, outlier_rate, seed=seed + 2)

    attack_type = np.array(["clean"] * len(y3), dtype=object)
    attack_type[:n][m1] = "label_flip"
    attack_type[:n][m2] = "backdoor"
    attack_type[m3] = "outlier"
    is_poison = attack_type != "clean"
    return X3, y3, is_poison, attack_type