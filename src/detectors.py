import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from model import make_model, train


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        return torch.softmax(logits, dim=1).numpy()


def label_error_scores(X, y, n_folds=5, epochs=3, seed=0):
    n = len(y)
    probs = np.zeros((n, 10), dtype="float32")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr, ho) in enumerate(skf.split(X, y)):
        print(f"fold {fold + 1}/{n_folds}")
        model = train(make_model(seed + fold), X[tr], y[tr], epochs=epochs)
        probs[ho] = predict_proba(model, X[ho])
    given_label_prob = probs[np.arange(n), y]
    return 1.0 - given_label_prob


def outlier_scores(X, n_components=30, seed=0):
    flat = X.reshape(len(X), -1)
    reduced = PCA(n_components=n_components, random_state=seed).fit_transform(flat)
    forest = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1)
    forest.fit(reduced)
    return -forest.score_samples(reduced)


def get_activations(model, X):
    model.eval()
    hidden = torch.nn.Sequential(*list(model.children())[:3])
    with torch.no_grad():
        return hidden(torch.from_numpy(X)).numpy()


def backdoor_scores(X, y, ref_model, epochs=5, seed=0, small_frac=0.35, agree_max=1.01):
    model = train(make_model(seed), X, y, epochs=epochs)
    acts = get_activations(model, X)
    scores = np.zeros(len(y), dtype="float32")
    for c in range(10):
        idx = np.where(y == c)[0]
        z = PCA(n_components=10, random_state=seed).fit_transform(acts[idx])
        km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(z)
        sizes = np.bincount(km.labels_, minlength=2)
        small = np.argmin(sizes)
        frac = sizes[small] / len(idx)

        small_idx = idx[km.labels_ == small]
        ref_pred = predict_proba(ref_model, X[small_idx]).argmax(axis=1)
        agree = (ref_pred == c).mean()

        flagged = frac < small_frac and agree < agree_max
        print(f"class {c}: small cluster = {frac:.1%} | ref agreement = {agree:.3f} | flagged = {flagged}")
        if flagged:
            scores[small_idx] = 1.0 - frac
    return scores