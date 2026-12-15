"""Audio loading and hand-crafted feature extraction.

Everything the project learns from is computed here: no pretrained network
is involved, which is what the course rules require.  A clip is described by

* 40 log-mel band means and standard deviations (the overall spectrum),
* 20 MFCC means and standard deviations (the timbre),
* 20 delta-MFCC means and standard deviations (how the timbre moves),
* 6 spectral descriptors, mean and standard deviation,
* spectral flux (how fast the spectrum changes), mean and standard deviation,
* 2 quality descriptors (silence fraction, loudness).

The same function is used by the notebook, the training script and the
Streamlit dashboard, so a clip uploaded in the app is described exactly the
same way as the clips the models were trained on.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from .config import DURATION, FEATURES_CSV, N_MELS, N_MFCC, SR


# ------------------------------------------------------------------ audio
def prepare_audio(y, sr: int, target_sr: int = SR, duration: float = DURATION):
    """Turn any recording into the exact signal every model was trained on.

    Mono, resampled to the working rate, cut to the first `duration` seconds
    (zero-padded when the clip is shorter) and peak-normalised. The training
    scripts and the app both call this one function, so an uploaded clip is
    prepared the same way as the 2000 clips the models saw.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    target = int(round(target_sr * duration))
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    peak = float(np.max(np.abs(y))) or 1.0
    return y / peak, target_sr       # peak normalisation, keeps gain out of the features


def load_audio(path, sr: int = SR, duration: float = DURATION):
    """Load a clip as mono float32 at the working sample rate, fixed length."""
    y, orig_sr = sf.read(str(path), always_2d=False)
    return prepare_audio(y, orig_sr, sr, duration)


# --------------------------------------------------------------- features
def extract_features(y: np.ndarray, sr: int = SR) -> dict:
    """Turn one waveform into a fixed-length, named feature vector."""
    f: dict[str, float] = {}

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, fmax=sr / 2)
    logS = librosa.power_to_db(S, ref=np.max)

    for i in range(N_MELS):
        f[f"mel_mean_{i:02d}"] = float(logS[i].mean())
        f[f"mel_std_{i:02d}"] = float(logS[i].std())

    mfcc = librosa.feature.mfcc(S=logS, n_mfcc=N_MFCC)
    d_mfcc = librosa.feature.delta(mfcc)
    for i in range(N_MFCC):
        f[f"mfcc_mean_{i:02d}"] = float(mfcc[i].mean())
        f[f"mfcc_std_{i:02d}"] = float(mfcc[i].std())
        f[f"dmfcc_mean_{i:02d}"] = float(d_mfcc[i].mean())
        f[f"dmfcc_std_{i:02d}"] = float(d_mfcc[i].std())

    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    for name, arr in [
        ("centroid", centroid), ("bandwidth", bandwidth), ("rolloff", rolloff),
        ("flatness", flatness), ("zcr", zcr), ("rms", rms),
    ]:
        f[f"{name}_mean"] = float(np.mean(arr))
        f[f"{name}_std"] = float(np.std(arr))

    flux = librosa.onset.onset_strength(S=logS, sr=sr)
    f["flux_mean"] = float(np.mean(flux))
    f["flux_std"] = float(np.std(flux))

    # quality descriptors: how much of the clip is silence, and how loud it is
    frame_db = 20 * np.log10(np.maximum(rms, 1e-10))
    f["silence_fraction"] = float(np.mean(frame_db < (frame_db.max() - 30)))
    f["loudness_db"] = float(frame_db.mean())

    # a silent or extremely short upload can produce a non-finite value;
    # replace it by 0 instead of letting NaN poison the whole feature row
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in f.items()}


def extract_features_file(path, sr: int = SR) -> dict:
    y, sr = load_audio(path, sr=sr)
    return extract_features(y, sr)


def feature_names() -> list[str]:
    return list(extract_features(np.zeros(int(SR * 0.5), dtype=np.float32)).keys())


# ------------------------------------------------------------------ table
def build_feature_table(df: pd.DataFrame, cache_path: Path = FEATURES_CSV,
                        force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Extract features for every row of `df`, with a CSV cache.

    Returns a frame with one row per clip: the metadata columns plus the
    feature columns.
    """
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        cached = pd.read_csv(cache_path)
        if set(cached["filename"]) == set(df["filename"]):
            # the cache stores feature values, never the location of the audio:
            # an absolute path written on another machine would break the re-run
            current = dict(zip(df["filename"], df["path"]))
            cached["path"] = cached["filename"].map(current)
            if verbose:
                print(f"loaded {len(cached)} cached feature rows from {cache_path.name}")
            return cached

    records = []
    for n, (_, row) in enumerate(df.iterrows(), start=1):
        rec = {"filename": row["filename"], "fold": int(row["fold"]),
               "target": int(row["target"]), "label": int(row["label"]),
               "category": row["category"], "path": row["path"]}
        rec.update(extract_features_file(row["path"]))
        records.append(rec)
        if verbose and n % 50 == 0:
            print(f"  extracted {n}/{len(df)}")
    table = pd.DataFrame(records)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache_path, index=False)
    if verbose:
        print(f"saved {len(table)} rows x {table.shape[1]} columns to {cache_path}")
    return table


def feature_columns(table: pd.DataFrame) -> list[str]:
    """The feature columns: everything that is not metadata."""
    meta = {"filename", "fold", "target", "label", "category", "path"}
    return [c for c in table.columns if c not in meta]


def split_xy(table: pd.DataFrame):
    cols = feature_columns(table)
    return table[cols].to_numpy(dtype=np.float64), table["label"].to_numpy()
