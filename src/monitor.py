import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


class BatchGate:
    def __init__(self, X_trusted, n_components=30, seed=0, mode="recon"):
        flat = X_trusted.reshape(len(X_trusted), -1)
        self.mode = mode
        self.pca = PCA(n_components=n_components, random_state=seed).fit(flat)
        self.forest = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1)
        self.forest.fit(self.pca.transform(flat))
        self.threshold = None

    def score(self, X):
        flat = X.reshape(len(X), -1)
        reduced = self.pca.transform(flat)
        if self.mode == "forest":
            return -self.forest.score_samples(reduced)
        rebuilt = self.pca.inverse_transform(reduced)
        return ((flat - rebuilt) ** 2).mean(axis=1)

    def calibrate(self, X_trusted_holdout, quantile=0.99):
        self.threshold = np.quantile(self.score(X_trusted_holdout), quantile)

    def check(self, X_batch, max_risky_frac=0.05):
        risky = self.score(X_batch) > self.threshold
        frac = risky.mean()
        return {"risky_frac": float(frac), "blocked": bool(frac > max_risky_frac)}

    def label_check(self, ref_model, X_batch, y_batch, baseline_disagree, margin=0.05):
        from detectors import predict_proba
        pred = predict_proba(ref_model, X_batch).argmax(axis=1)
        disagree = float((pred != y_batch).mean())
        return {"disagree": disagree, "blocked": bool(disagree > baseline_disagree + margin)}