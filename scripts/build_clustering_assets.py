"""Precompute the clustering page and the class-spectrum/importance panels.

Everything the Clustering page and the extra analytics panels show is computed
here once and shipped as a small JSON, so the app never runs k-means, PCA or a
silhouette pass on the visitor's machine.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACT_DIR, FEATURES_CSV, N_CLASSES, SEED
from src.data_io import class_names, load_metadata
from src.features import feature_columns

OUT = ARTIFACT_DIR / "clustering.json"
INSIGHTS = ARTIFACT_DIR / "insights.json"
K = N_CLASSES


def purity(y_true: np.ndarray, labels: np.ndarray) -> float:
    total = 0
    for c in np.unique(labels):
        members = y_true[labels == c]
        if len(members):
            total += np.bincount(members).max()
    return float(total / len(y_true))


def main() -> None:
    df = load_metadata()
    table = pd.read_csv(FEATURES_CSV)
    cols = feature_columns(table)
    X = table[cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    names = class_names(df)
    print(f"{X.shape} features, {len(names)} classes", flush=True)

    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Xs)
    labels = km.labels_
    sil = float(silhouette_score(Xs, labels, sample_size=1500, random_state=SEED))
    pca = PCA(n_components=2, random_state=SEED).fit(Xs)
    xy = pca.transform(Xs)

    diagnostics = []
    for k in (5, 10, 20, 30, 40, 50, 60):
        m = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        diagnostics.append({
            "k": k,
            "inertia": round(float(m.inertia_), 1),
            "silhouette": round(float(silhouette_score(Xs, m.labels_, sample_size=1500,
                                                       random_state=SEED)), 4),
        })
        print("  k", k, "done", flush=True)

    comps = []
    for c in range(K):
        member = y[labels == c]
        if not len(member):
            comps.append({"cluster": c, "size": 0, "top": []})
            continue
        counts = np.bincount(member, minlength=len(names))
        top = counts.argsort()[::-1][:3]
        comps.append({
            "cluster": c, "size": int(len(member)),
            "top": [{"class": names[i], "count": int(counts[i]),
                     "share": round(float(counts[i] / len(member)), 3)}
                    for i in top if counts[i] > 0],
        })

    payload = {
        "k": K,
        "method": ("k-means with k=50 on the 176 standardised hand-crafted features, "
                   "projected to two dimensions with PCA"),
        "silhouette": round(sil, 4),
        "ari": round(float(adjusted_rand_score(y, labels)), 4),
        "nmi": round(float(normalized_mutual_info_score(y, labels)), 4),
        "purity": round(purity(y, labels), 4),
        "explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "diagnostics": diagnostics,
        "compositions": comps,
        "x": [round(float(v), 4) for v in xy[:, 0]],
        "y": [round(float(v), 4) for v in xy[:, 1]],
        "cluster": labels.astype(int).tolist(),
        "label": y.astype(int).tolist(),
    }
    OUT.write_text(json.dumps(payload))
    print(f"clustering -> {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)", flush=True)

    mel_cols = [c for c in cols if c.startswith("mel_mean_")]
    idx = [cols.index(c) for c in mel_cols]
    spectra = []
    for i, name in enumerate(names):
        spectra.append({"class": name,
                        "mean": [round(float(v), 2) for v in X[y == i][:, idx].mean(axis=0)]})
    rf = Pipeline([("scaler", StandardScaler()),
                   ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))])
    rf.fit(X, y)
    imp = rf.named_steps["clf"].feature_importances_
    order = np.argsort(imp)[::-1][:20]
    insights = {
        "mel_bands": [c.replace("mel_mean_", "") for c in mel_cols],
        "spectra": spectra,
        "importance": [{"feature": cols[i], "importance": round(float(imp[i]), 5)} for i in order],
    }
    INSIGHTS.write_text(json.dumps(insights))
    print(f"insights -> {INSIGHTS} ({INSIGHTS.stat().st_size / 1e3:.0f} kB)", flush=True)


if __name__ == "__main__":
    main()
