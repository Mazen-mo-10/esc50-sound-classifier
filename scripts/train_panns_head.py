"""5-fold cross-validated classifier head on the frozen PANNs CNN14 embeddings."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODEL_DIR, RESULTS_DIR, SEED
from src.data_io import class_names, load_metadata
from src.evaluate import score_predictions, summarise
from src.pretrained import PANNS_CACHE

OUT_JSON = RESULTS_DIR / "panns_cv.json"


def main() -> None:
    df = load_metadata()
    X = np.load(PANNS_CACHE)
    y = df["label"].to_numpy()
    folds = df["fold"].to_numpy()
    names = class_names(df)
    print(f"{X.shape} embeddings, {len(names)} classes", flush=True)

    t0 = time.time()
    oof = np.full(len(y), -1, dtype=int)
    per_fold = []
    for f in range(1, 6):
        tr, te = folds != f, folds == f
        head = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, C=1.0, random_state=SEED))])
        head.fit(X[tr], y[tr])
        pred = head.predict(X[te])
        oof[te] = pred
        per_fold.append({"fold": f, "accuracy": float((pred == y[te]).mean()),
                         "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0))})
        print(f"  panns fold {f}: acc {per_fold[-1]['accuracy']:.3f}", flush=True)

    scored = score_predictions(y, oof, names)
    summary = summarise(per_fold)
    final = Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, C=1.0, random_state=SEED))])
    final.fit(X, y)
    path = MODEL_DIR / "panns_head.joblib"
    joblib.dump(final, path, compress=3)

    out = {"protocol": "official ESC-50 folds 1-5, out-of-fold predictions",
           "models": {"panns": {
               "name": "PANNs CNN14 (frozen) + logistic head", "kind": "deep",
               **summary, "per_fold": per_fold, "runtime_s": round(time.time() - t0, 1),
               "per_class": scored["per_class"], "confusion": scored["confusion"],
               "embedding_dim": int(X.shape[1]),
               "artifact": "artifacts/models/panns_head.joblib",
               "artifact_mb": round(path.stat().st_size / 1e6, 2),
           }}}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"panns: {summary['accuracy_mean']:.3f} +/- {summary['accuracy_std']:.3f}")
    print("saved", OUT_JSON)


if __name__ == "__main__":
    main()
