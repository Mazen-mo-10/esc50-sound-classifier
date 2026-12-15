"""Measure per-clip inference time and peak memory for every shipped model.

Each model is benchmarked in its own process (`python scripts/benchmark_inference.py <slug>`)
so the peak RSS figure belongs to that model alone. These are the numbers the
Streamlit app and the README quote for latency and RAM.

    python scripts/benchmark_inference.py all      # runs every model in turn
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODEL_DIR, RESULTS_DIR

N_CLIPS = 15
OUT_JSON = RESULTS_DIR / "inference_benchmark.json"


def _clips():
    from src.data_io import load_metadata

    df = load_metadata()
    # spread the sample over the dataset instead of taking the first rows
    idx = np.linspace(0, len(df) - 1, N_CLIPS).astype(int)
    return [df["path"].iloc[i] for i in idx]


def bench(slug: str) -> dict:
    import torch

    torch.set_num_threads(1)
    from src.features import extract_features_file, load_audio

    paths = _clips()
    t0 = time.time()
    if slug in ("svm", "logreg", "rf", "gnb", "knn"):
        import joblib
        import pandas as pd

        from src.config import LABELS_JSON
        cols = json.loads(LABELS_JSON.read_text())["feature_columns"]
        model = joblib.load(MODEL_DIR / f"{slug}.joblib")
        rows = [extract_features_file(p) for p in paths]
        X = pd.DataFrame(rows)[cols].to_numpy(dtype=np.float64)
        model.predict(X[:2])                      # warm up
        t = time.time()
        for i in range(len(X)):
            model.predict(X[i:i + 1])
        per_clip = (time.time() - t) / len(X)
        n_params = 0
    elif slug == "cnn":
        from src.deep import cnn_predict, log_mel_image, standardise_images

        ckpt = torch.load(MODEL_DIR / "cnn.pt", weights_only=False)
        from src.deep import small_cnn

        model = small_cnn(ckpt["n_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        imgs = np.empty((len(paths), 1, 64, 128), dtype=np.float32)
        for i, p in enumerate(paths):
            y, sr = load_audio(p)
            imgs[i, 0] = log_mel_image(y, sr)
        imgs = standardise_images(imgs)
        cnn_predict(model, imgs[:2])
        t = time.time()
        for i in range(len(imgs)):
            cnn_predict(model, imgs[i:i + 1])
        per_clip = (time.time() - t) / len(imgs)
        n_params = int(sum(p.numel() for p in model.parameters()))
    elif slug in ("ast", "panns"):
        import joblib

        from src.config import AST_NAME
        from src.features import load_audio as _load

        head = joblib.load(MODEL_DIR / f"{slug}_head.joblib")
        if slug == "ast":
            from src.deep import ast_embedding, load_ast

            extractor, encoder = load_ast()
            embed = lambda y, sr: ast_embedding(y, sr, extractor, encoder)
            n_params = int(sum(p.numel() for p in encoder.parameters()))
        else:
            from src.pretrained import load_panns, panns_embedding

            tagger = load_panns()
            embed = lambda y, sr: panns_embedding(y, sr, tagger)
            n_params = int(sum(p.numel() for p in tagger.model.parameters()))
        ys = [_load(p) for p in paths]
        embed(*ys[0])                              # warm up
        t = time.time()
        for y, sr in ys:
            head.predict(embed(y, sr)[None, :])
        per_clip = (time.time() - t) / len(ys)
    else:
        raise SystemExit(f"unknown model {slug}")

    return {
        "model": slug,
        "seconds_per_clip": round(per_clip, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
        "parameters": n_params,
        "clips": len(paths),
        "total_s": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target == "all":
        results = []
        for slug in ["svm", "logreg", "rf", "gnb", "knn", "cnn", "ast", "panns"]:
            if slug in ("ast", "panns") and not (MODEL_DIR / f"{slug}_head.joblib").is_file():
                continue
            out = subprocess.run([sys.executable, __file__, slug], capture_output=True, text=True)
            if out.returncode == 0:
                rec = json.loads(out.stdout.strip().splitlines()[-1])
                results.append(rec)
                print(f"{rec['model']:8s} {rec['seconds_per_clip']:6.2f} s/clip  "
                      f"{rec['peak_rss_mb']:5.0f} MB peak  {rec['parameters']:>10,} params", flush=True)
            else:
                print(f"{slug} failed: {out.stderr[-300:]}")
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print("saved", OUT_JSON)
    else:
        print(json.dumps(bench(target)))
