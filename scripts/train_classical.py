"""5-fold cross-validated classical baselines on the hand-crafted features.

Every model is a scikit-learn Pipeline whose first step is StandardScaler, so
the scaler is fitted inside each training fold only and the test fold never
influences it. Same features, same folds, same scoring for all four models.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES_CSV, MODEL_DIR, RESULTS_DIR, SEED
from src.data_io import class_names, load_metadata
from src.evaluate import score_predictions, summarise
from src.features import feature_columns

OUT_JSON = RESULTS_DIR / "classical_cv.json"


def model_zoo(seed: int = SEED) -> dict:
    def pipe(clf):
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    return {
        "knn": ("K-Nearest Neighbours (k=5)",
                pipe(KNeighborsClassifier(n_neighbors=5))),
        "logreg": ("Logistic Regression",
                   pipe(LogisticRegression(max_iter=3000, C=1.0, random_state=seed))),
        "svm": ("Support Vector Machine (RBF)",
                pipe(SVC(C=10, gamma="scale", probability=True, random_state=seed))),
        "rf": ("Random Forest (300 trees)",
               pipe(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1))),
        "gnb": ("Gaussian Naive Bayes", pipe(GaussianNB())),
    }


def main() -> None:
    df = load_metadata()
    table = pd.read_csv(FEATURES_CSV)
    cols = feature_columns(table)
    if list(table["filename"]) != list(df["filename"]):
        raise SystemExit("feature table rows do not line up with the metadata")
    X = table[cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    names = class_names(df)
    folds = df["fold"].to_numpy()
    print(f"{X.shape[0]} clips, {X.shape[1]} features, {len(names)} classes")

    out = {"protocol": "official ESC-50 folds 1-5, out-of-fold predictions", "models": {}}
    for slug, (label, proto) in model_zoo().items():
        t0 = time.time()
        oof = np.full(len(y), -1, dtype=int)
        per_fold = []
        for f in range(1, 6):
            tr, te = folds != f, folds == f
            model = proto
            model.fit(X[tr], y[tr])
            pred = model.predict(X[te])
            oof[te] = pred
            per_fold.append({"fold": f, "accuracy": float((pred == y[te]).mean()),
                             "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0))})
            print(f"  {slug} fold {f}: acc {per_fold[-1]['accuracy']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        scored = score_predictions(y, oof, names)
        summary = summarise(per_fold)
        # refit on everything for the app, and record the artifact size
        final = proto
        final.fit(X, y)
        path = MODEL_DIR / f"{slug}.joblib"
        joblib.dump(final, path, compress=3)
        n_params = (len(final.named_steps["clf"].classes_) if hasattr(final.named_steps["clf"], "classes_") else 0)
        out["models"][slug] = {
            "name": label, "kind": "classical",
            **summary,
            "runtime_s": round(time.time() - t0, 1),
            "per_fold": per_fold,
            "per_class": scored["per_class"],
            "confusion": scored["confusion"],
            "artifact": str(path.relative_to(path.parents[2])),
            "artifact_mb": round(path.stat().st_size / 1e6, 2),
        }
        print(f"{slug}: {summary['accuracy_mean']:.3f} +/- {summary['accuracy_std']:.3f} "
              f"({out['models'][slug]['runtime_s']:.0f} s)", flush=True)
        OUT_JSON.write_text(json.dumps(out, indent=2))
    print("saved", OUT_JSON)


if __name__ == "__main__":
    main()
