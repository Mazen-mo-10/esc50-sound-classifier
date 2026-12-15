"""A scaler plus a logistic regression, as plain numpy.

The classifier heads on top of the frozen AST and PANNs embeddings are a
StandardScaler followed by a multinomial logistic regression. Shipping them as
pickled scikit-learn objects means the deployed app needs the exact scikit-learn
that wrote them, and a mismatch breaks the two models the app is about.

`export_heads.py` writes the same numbers as an .npz, and this class does the
prediction in numpy, so nothing in the deep path depends on a pickle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class LinearHead:
    """Standardise, then softmax over a linear model. Same maths as sklearn."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray,
                 intercept: np.ndarray, classes: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)
        self.classes_ = np.asarray(classes, dtype=int)

    @classmethod
    def load(cls, path: str | Path) -> "LinearHead":
        with np.load(path) as data:
            return cls(data["mean"], data["scale"], data["coef"], data["intercept"],
                       data["classes"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Z = (X - self.mean) / self.scale
        logits = Z @ self.coef.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, mean=self.mean, scale=self.scale, coef=self.coef,
                            intercept=self.intercept, classes=self.classes_)
