"""Dataset download and metadata handling for ESC-50.

The audio is never committed to git: `download_dataset` fetches the official
repository archive from GitHub, unpacks the 2000 clips and the official
metadata (`meta/esc50.csv`, which carries the 5 predefined folds), and the
rest of the project only ever reads the CSV.
"""
from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from .config import AUDIO_DIR, DATA_DIR, DATASET_ZIP_URL, META_CSV, N_CLASSES, N_FOLDS


def download_dataset(dest: Path = DATA_DIR, force: bool = False, verbose: bool = True) -> Path:
    """Download ESC-50 (2000 clips + official metadata) into `dest`.

    Idempotent: does nothing when the audio and the metadata are already there.
    """
    dest = Path(dest)
    audio_dir = dest / "audio"
    meta_csv = dest / "meta" / "esc50.csv"
    if not force and meta_csv.is_file() and audio_dir.is_dir() and len(list(audio_dir.glob("*.wav"))) == 2000:
        if verbose:
            print(f"ESC-50 already present in {dest} (2000 clips)")
        return dest

    if verbose:
        print(f"downloading {DATASET_ZIP_URL} (~616 MB) ...")
    with urlopen(DATASET_ZIP_URL, timeout=600) as resp:
        blob = resp.read()
    if verbose:
        print(f"  got {len(blob) / 1e6:.0f} MB")

    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_csv.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for info in zf.infolist():
            name = info.filename
            if "/audio/" in name and name.endswith(".wav"):
                with zf.open(info) as src, open(audio_dir / Path(name).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif name.endswith("meta/esc50.csv"):
                with zf.open(info) as src, open(meta_csv, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif name.endswith("LICENSE"):
                with zf.open(info) as src, open(dest / "LICENSE", "wb") as dst:
                    shutil.copyfileobj(src, dst)
    if verbose:
        print(f"  wrote {len(list(audio_dir.glob('*.wav')))} clips to {audio_dir}")
        print(f"  metadata: {meta_csv}")
    return dest


def load_metadata(meta_csv: Path = META_CSV, audio_dir: Path = AUDIO_DIR) -> pd.DataFrame:
    """Official metadata as a frame with an absolute `path` per clip."""
    df = pd.read_csv(meta_csv)
    missing = [c for c in ("filename", "fold", "target", "category") if c not in df.columns]
    if missing:
        raise ValueError(f"{meta_csv} is missing columns {missing}")
    if len(df) != 2000:
        raise ValueError(f"expected 2000 rows in {meta_csv}, found {len(df)}")
    if sorted(df["fold"].unique().tolist()) != list(range(1, N_FOLDS + 1)):
        raise ValueError(f"expected folds 1..{N_FOLDS}, found {sorted(df['fold'].unique())}")
    if df["target"].nunique() != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES} classes, found {df['target'].nunique()}")
    df = df.copy()
    df["path"] = [str(Path(audio_dir) / f) for f in df["filename"]]
    df["label"] = df["target"].astype(int)
    return df


def class_names(df: pd.DataFrame) -> list[str]:
    """Class names ordered by the official integer target (0..49)."""
    pairs = df.drop_duplicates("target")[["target", "category"]].sort_values("target")
    return pairs["category"].tolist()


def describe(df: pd.DataFrame) -> dict:
    return {
        "clips": int(len(df)),
        "classes": int(df["target"].nunique()),
        "folds": {int(k): int(v) for k, v in df["fold"].value_counts().sort_index().items()},
        "per_class": int(df.groupby("target").size().min()),
    }
