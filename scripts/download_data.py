"""Download the ESC-50 dataset (2000 clips + official metadata).

Usage:
    python scripts/download_data.py            # into ./data
    ESC50_DEST=/somewhere python scripts/download_data.py

Source: https://github.com/karolpiczak/ESC-50 (the dataset's own repository),
archive of the master branch. The audio is not committed to this repo, so this
script is the reproducible way to get it; `src/data_io.download_dataset` does
the work and is idempotent.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_io import describe, download_dataset, load_metadata

if __name__ == "__main__":
    import os

    dest = Path(os.environ.get("ESC50_DEST", Path(__file__).resolve().parents[1] / "data"))
    download_dataset(dest)
    df = load_metadata(meta_csv=dest / "meta" / "esc50.csv", audio_dir=dest / "audio")
    print(describe(df))
