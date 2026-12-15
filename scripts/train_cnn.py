"""5-fold cross-validated small CNN on the 64 x 128 log-mel images.

Same folds and same clips as the classical models; the CNN just sees the
time-frequency image instead of the 176 summary numbers. Fold checkpoints are
written as soon as each fold finishes so an interrupted run resumes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MEL_CACHE, MODEL_DIR, RESULTS_DIR, SEED
from src.data_io import class_names, load_metadata
from src.deep import build_mel_images, cnn_predict, train_cnn
from src.evaluate import score_predictions, summarise

OUT_JSON = RESULTS_DIR / "cnn_cv.json"
CKPT = RESULTS_DIR / "cnn_folds.pt"
EPOCHS = 40


def main() -> None:
    df = load_metadata()
    images = build_mel_images(df)
    y = df["label"].to_numpy()
    folds = df["fold"].to_numpy()
    names = class_names(df)
    print(f"{images.shape} images, {len(names)} classes", flush=True)

    t0 = time.time()
    oof = np.full(len(y), -1, dtype=int)
    per_fold, histories = [], {}
    done = {}
    if CKPT.is_file():
        done = torch.load(CKPT, weights_only=False)
        print(f"resuming, folds already done: {sorted(done)}", flush=True)

    for f in range(1, 6):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        if f in done:
            oof[te] = done[f]["pred"]
            per_fold.append(done[f]["score"])
            histories[f] = done[f]["history"]
            print(f"  fold {f}: cached acc {done[f]['score']['accuracy']:.3f}", flush=True)
            continue
        ft = time.time()
        model, hist = train_cnn(images, y, tr, val_idx=te, epochs=EPOCHS, seed=SEED)
        pred = cnn_predict(model, images[te])
        acc = float((pred == y[te]).mean())
        print(f"  fold {f}: acc {acc:.3f}  ({time.time() - ft:.0f} s)", flush=True)
        oof[te] = pred
        per_fold.append({"fold": f, "accuracy": acc,
                         "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0))})
        histories[f] = hist
        done[f] = {"pred": pred, "score": per_fold[-1], "history": hist,
                   "state_dict": model.state_dict()}
        torch.save(done, CKPT)

    scored = score_predictions(y, oof, names)
    summary = summarise(per_fold)

    # final model on all 2000 clips, for the app
    print("training the final CNN on all clips ...", flush=True)
    final, final_hist = train_cnn(images, y, np.arange(len(y)), epochs=EPOCHS, seed=SEED)
    path = MODEL_DIR / "cnn.pt"
    torch.save({"state_dict": final.state_dict(), "n_classes": len(names),
                "architecture": "small_cnn 3x conv on 64x128 log-mel"}, path)

    out = {"protocol": "official ESC-50 folds 1-5, out-of-fold predictions",
           "models": {"cnn": {
               "name": "Small CNN (log-mel)", "kind": "deep",
               **summary, "epochs": EPOCHS, "per_fold": per_fold,
               "runtime_s": round(time.time() - t0, 1),
               "per_class": scored["per_class"], "confusion": scored["confusion"],
               "parameters": int(sum(p.numel() for p in final.parameters())),
               "artifact": "artifacts/models/cnn.pt",
               "artifact_mb": round(path.stat().st_size / 1e6, 2),
               "history": {str(k): v for k, v in histories.items()},
               "final_history": final_hist,
           }}}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"cnn: {summary['accuracy_mean']:.3f} +/- {summary['accuracy_std']:.3f} "
          f"({out['models']['cnn']['runtime_s']:.0f} s)")
    print("saved", OUT_JSON)


if __name__ == "__main__":
    main()
