"""Shared scoring helpers so every model is measured the same way.

The protocol is the official ESC-50 one: the five predefined folds in
`meta/esc50.csv`. For each fold the model is fitted on the other four folds
and scored on that fold, so every clip is predicted exactly once by a model
that never saw it. The out-of-fold predictions are then used for the per-class
report and the confusion matrix.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    rep = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                target_names=class_names, output_dict=True, zero_division=0)
    per_class = []
    for name in class_names:
        r = rep[name]
        per_class.append({"class": name, "precision": float(r["precision"]),
                          "recall": float(r["recall"]), "f1": float(r["f1-score"]),
                          "support": int(r["support"])})
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
    }


def summarise(per_fold: list[dict]) -> dict:
    """Mean +/- std of the per-fold accuracy and macro F1."""
    acc = np.array([f["accuracy"] for f in per_fold], dtype=float)
    f1 = np.array([f["f1_macro"] for f in per_fold], dtype=float)
    return {
        "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std(ddof=1)),
        "f1_macro_mean": float(f1.mean()), "f1_macro_std": float(f1.std(ddof=1)),
        "per_fold_accuracy": acc.tolist(),
        "per_fold_f1_macro": f1.tolist(),
    }
