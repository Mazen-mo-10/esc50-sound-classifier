"""Merge every model's cross-validation results into one metrics file.

`artifacts/metrics.json` is what the Streamlit app reads for its results
tables, per-class charts and confusion matrices, so the app never hard-codes a
number that the training scripts did not measure.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ARTIFACT_DIR, ROOT, METRICS_JSON, MODEL_DIR, RESULTS_DIR
from src.data_io import class_names, describe, load_metadata

SOURCES = {
    "classical": RESULTS_DIR / "classical_cv.json",
    "cnn": RESULTS_DIR / "cnn_cv.json",
    "ast": RESULTS_DIR / "ast_cv.json",
    "panns": RESULTS_DIR / "panns_cv.json",
}


def main() -> None:
    df = load_metadata()
    names = class_names(df)
    models = {}
    for kind, path in SOURCES.items():
        if not path.is_file():
            print(f"missing {path.name}, skipped")
            continue
        models.update(json.loads(path.read_text())["models"])

    # artifact sizes are read from disk so they can never go stale
    for model in models.values():
        artifact = model.get("artifact")
        if artifact and (ROOT / artifact).is_file():
            model["artifact_mb"] = round((ROOT / artifact).stat().st_size / 1e6, 2)

    rows = sorted(models.values(), key=lambda m: -m["accuracy_mean"])
    artifacts = []
    for p in sorted(MODEL_DIR.glob("*")):
        artifacts.append({"file": f"artifacts/models/{p.name}",
                          "mb": round(p.stat().st_size / 1e6, 2)})
    for extra in ("labels.json",):
        p = ARTIFACT_DIR / extra
        if p.is_file():
            artifacts.append({"file": f"artifacts/{extra}",
                              "mb": round(p.stat().st_size / 1e6, 2)})

    metrics = {
        "dataset": {
            "name": "ESC-50",
            "source": "https://github.com/karolpiczak/ESC-50",
            **describe(df),
            "duration_s": 5.0,
            "sample_rate": 22050,
        },
        "protocol": ("official ESC-50 folds 1-5; each model is fitted on four folds and "
                     "scored on the fifth, so every clip is predicted once by a model that "
                     "never saw it; accuracy is the mean +/- std over the five folds and the "
                     "per-class report comes from the pooled out-of-fold predictions"),
        "classes": names,
        "models": {m["name"]: m for m in rows},
        "artifacts": artifacts,
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))

    lines = ["model,kind,accuracy_mean,accuracy_std,f1_macro_mean,runtime_s,artifact"]
    for m in rows:
        lines.append(f"{m['name']},{m['kind']},{m['accuracy_mean']:.4f},{m['accuracy_std']:.4f},"
                     f"{m['f1_macro_mean']:.4f},{m['runtime_s']},{m.get('artifact','')}")
    (RESULTS_DIR / "summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {METRICS_JSON} ({METRICS_JSON.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
