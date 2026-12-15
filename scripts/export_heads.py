"""Export the AST and PANNs heads to numpy so no pickle is needed at inference.

Run once after training: writes artifacts/models/<slug>_head.npz next to the
joblib file. The app prefers the .npz and falls back to the joblib if it is
missing, so the two must agree; this script checks that on the training
embeddings before writing.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACT_DIR, AST_CACHE, MODEL_DIR, PROCESSED_DIR  # noqa: E402
from src.heads import LinearHead  # noqa: E402


def export(slug: str, embeddings: Path) -> None:
    model = joblib.load(MODEL_DIR / f"{slug}_head.joblib")
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    head = LinearHead(scaler.mean_, scaler.scale_, clf.coef_, clf.intercept_, clf.classes_)
    out = MODEL_DIR / f"{slug}_head.npz"
    head.save(out)

    X = np.load(embeddings)[:200].astype(np.float64)
    ref = model.predict_proba(X)
    got = head.predict_proba(X)
    delta = float(np.abs(ref - got).max())
    print(f"{slug}: {out.name} {out.stat().st_size / 1e3:.0f} kB, "
          f"max |sklearn - numpy| = {delta:.2e}")
    if delta > 1e-9:
        raise SystemExit(f"{slug}: numpy head does not match the sklearn model")


if __name__ == "__main__":
    export("ast", AST_CACHE)
    export("panns", PROCESSED_DIR / "panns_embeddings.npy")
