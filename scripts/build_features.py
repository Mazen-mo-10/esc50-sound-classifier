"""Build the hand-crafted feature table for all 2000 ESC-50 clips."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES_CSV, LABELS_JSON
from src.data_io import class_names, describe, load_metadata
from src.features import build_feature_table, feature_columns

if __name__ == "__main__":
    df = load_metadata()
    print(json.dumps(describe(df)))
    table = build_feature_table(df, cache_path=FEATURES_CSV)
    cols = feature_columns(table)
    print(f"{len(table)} rows x {len(cols)} features -> {FEATURES_CSV}")
    LABELS_JSON.write_text(json.dumps({
        "classes": class_names(df),
        "n_classes": len(class_names(df)),
        "n_clips": int(len(df)),
        "n_features": len(cols),
        "feature_columns": cols,
    }, indent=2))
    print(f"labels -> {LABELS_JSON}")
