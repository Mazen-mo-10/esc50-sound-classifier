"""Second pretrained backbone: PANNs CNN14 (AudioSet), used frozen.

The official PANNs checkpoint is hosted on Zenodo, which refuses downloads from
this machine, so the weights are fetched from the Hugging Face mirror
`nicofarr/panns_Cnn14` (same Cnn14 architecture, AudioSet-trained, mAP 0.431)
and loaded into the reference `panns_inference` Cnn14 definition.

Like AST, the encoder stays frozen: every clip becomes one 2048-number
embedding and only a small head on top is trained.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR
from .features import load_audio

PANNS_SR = 32_000
PANNS_MIRROR = "https://huggingface.co/nicofarr/panns_Cnn14/resolve/main/model.safetensors"
PANNS_CKPT = Path(os.path.expanduser("~/panns_data/Cnn14_mAP=0.431.pth"))
PANNS_CACHE = PROCESSED_DIR / "panns_embeddings.npy"
PANNS_PROGRESS = PROCESSED_DIR / "panns_embeddings_progress.json"


def ensure_panns_checkpoint(verbose: bool = True) -> Path:
    """Make sure a panns-format checkpoint exists locally (converting the mirror once)."""
    import torch
    from panns_inference.models import Cnn14

    if PANNS_CKPT.is_file() and PANNS_CKPT.stat().st_size > 3e8:
        return PANNS_CKPT

    from safetensors.torch import load_file
    from urllib.request import urlretrieve

    raw = Path(os.path.expanduser("~/panns_data/panns_cnn14.safetensors"))
    if not raw.is_file() or raw.stat().st_size < 3e8:
        if verbose:
            print(f"downloading {PANNS_MIRROR}")
        urlretrieve(PANNS_MIRROR, raw)
    sd = load_file(str(raw))
    # the mirror wraps the encoder in a `backbone` attribute: strip that prefix
    if all(k.startswith("backbone.") for k in sd):
        sd = {k[len("backbone."):]: v for k, v in sd.items()}
    model = Cnn14(sample_rate=PANNS_SR, window_size=1024, hop_size=320, mel_bins=64,
                  fmin=50, fmax=14000, classes_num=527)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose:
        print(f"panns weights: {len(missing)} missing, {len(unexpected)} unexpected keys")
    if len(missing) > 8:
        raise RuntimeError(f"panns checkpoint does not match Cnn14: {missing[:8]}")
    PANNS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, PANNS_CKPT)
    if verbose:
        print(f"wrote {PANNS_CKPT} ({PANNS_CKPT.stat().st_size / 1e6:.0f} MB)")
    return PANNS_CKPT


def load_panns():
    import torch
    from panns_inference import AudioTagging

    torch.set_num_threads(1)
    return AudioTagging(checkpoint_path=str(ensure_panns_checkpoint()), device="cpu")


def panns_embedding(y: np.ndarray, sr: int, tagger) -> np.ndarray:
    import librosa

    if sr != PANNS_SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=PANNS_SR)
    _, emb = tagger.inference(y[None, :])
    return np.asarray(emb, dtype=np.float32)[0]


def build_panns_embeddings(df: pd.DataFrame, cache_path: Path = PANNS_CACHE,
                           progress_path: Path = PANNS_PROGRESS, verbose: bool = True) -> np.ndarray:
    cache_path, progress_path = Path(cache_path), Path(progress_path)
    done: list[str] = []
    if progress_path.is_file() and cache_path.is_file():
        done = json.loads(progress_path.read_text())["done"]
        emb = np.load(cache_path)
        if emb.shape[0] != len(df):
            done = []
    if not done:
        emb = np.zeros((len(df), 2048), dtype=np.float32)

    done_set = set(done)
    todo = [(i, p) for i, p in enumerate(df["path"]) if df["filename"].iloc[i] not in done_set]
    if not todo:
        if verbose:
            print(f"all {len(df)} PANNs embeddings cached in {cache_path.name}")
        return emb

    tagger = load_panns()
    t0 = time.time()
    for n, (i, path) in enumerate(todo, start=1):
        y, sr = load_audio(path)
        emb[i] = panns_embedding(y, sr, tagger)
        done.append(df["filename"].iloc[i])
        if n % 25 == 0 or n == len(todo):
            np.save(cache_path, emb)
            progress_path.write_text(json.dumps({"done": done}))
            rate = (time.time() - t0) / n
            print(f"  panns {len(done)}/{len(df)}  {rate:.2f} s/clip  "
                  f"eta {rate * (len(todo) - n) / 60:.0f} min", flush=True)
    np.save(cache_path, emb)
    progress_path.write_text(json.dumps({"done": done}))
    return emb
