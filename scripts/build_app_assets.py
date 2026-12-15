"""Build the small assets the Streamlit app ships with.

1. `app/samples/` - one ESC-50 clip per class (50 files, ~21 MB), so the
   "try a random clip" button works without downloading the 616 MB dataset.
2. `artifacts/umap.json` - a precomputed 2-D UMAP of the 2000 clips from their
   AST embeddings, so the embedding map is instant instead of a minutes-long
   computation on the visitor's machine.
3. `artifacts/dataset_summary.json` - counts and audio facts used by the
   analytics page.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACT_DIR, AST_CACHE
from src.data_io import class_names, describe, load_metadata


def build_samples(df, names) -> list[dict]:
    out_dir = ROOT / "app" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for target, name in enumerate(names):
        row = df[df["target"] == target].iloc[0]
        dest = out_dir / f"{target:02d}_{name}.wav"
        if not dest.is_file():
            shutil.copyfile(row["path"], dest)
        rows.append({"file": dest.name, "label": int(target), "category": name,
                     "source": row["filename"]})
    (ROOT / "app" / "samples" / "samples.json").write_text(json.dumps(rows, indent=2))
    total = sum(f.stat().st_size for f in out_dir.glob("*.wav"))
    print(f"{len(rows)} sample clips, {total / 1e6:.1f} MB -> {out_dir}")
    return rows


def build_umap(df) -> dict:
    import umap

    X = np.load(AST_CACHE)
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                        random_state=42, n_jobs=1)
    xy = reducer.fit_transform(X)
    payload = {
        "method": "UMAP (n_neighbors=15, min_dist=0.1, cosine) on the frozen AST embeddings",
        "x": [round(float(v), 4) for v in xy[:, 0]],
        "y": [round(float(v), 4) for v in xy[:, 1]],
        "label": df["label"].astype(int).tolist(),
        "filename": df["filename"].tolist(),
    }
    out = ARTIFACT_DIR / "umap.json"
    out.write_text(json.dumps(payload))
    print(f"umap {xy.shape} -> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return payload


def main() -> None:
    df = load_metadata()
    names = class_names(df)
    build_samples(df, names)
    summary = describe(df)
    summary["class_names"] = names
    summary["audio"] = {"sample_rate_hz": 44100, "working_sample_rate_hz": 22050,
                        "duration_s": 5.0, "channels": 1,
                        "license": "CC BY-NC 3.0 (ESC-50, Karol J. Piczak)"}
    (ARTIFACT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"dataset summary -> {ARTIFACT_DIR / 'dataset_summary.json'}")
    build_umap(df)


if __name__ == "__main__":
    main()
