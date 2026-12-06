import torch
import torch.nn as nn

def make_model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

def train(model, X, y, epochs=5, lr=1e-3, batch_size=128):
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = len(yt)
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"epoch {epoch + 1}: loss {total / n:.4f}")
    return model

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X)).argmax(dim=1).numpy()
    return (preds == y).mean()

def attack_success_rate(model, X_test, y_test, target_class=0, trigger_size=3):
    from attacks import add_trigger
    keep = y_test != target_class
    X_trig = add_trigger(X_test[keep], trigger_size)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_trig)).argmax(dim=1).numpy()
    return (preds == target_class).mean()