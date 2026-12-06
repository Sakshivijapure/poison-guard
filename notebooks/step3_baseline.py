import sys
sys.path.append("src")
from data_loader import load_fashion_mnist
from model import make_model, train, accuracy

X, y, Xt, yt = load_fashion_mnist()
model = train(make_model(), X, y)
print("Clean test accuracy:", accuracy(model, Xt, yt))