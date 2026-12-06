import numpy as np
from torchvision import datasets

def load_fashion_mnist(root="data"):
    train = datasets.FashionMNIST(root, train=True, download=True)
    test = datasets.FashionMNIST(root, train=False, download=True)
    X_train = train.data.numpy().astype("float32") / 255.0
    y_train = train.targets.numpy().astype("int64")
    X_test = test.data.numpy().astype("float32") / 255.0
    y_test = test.targets.numpy().astype("int64")
    return X_train, y_train, X_test, y_test