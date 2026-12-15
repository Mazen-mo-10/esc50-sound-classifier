"""Second pretrained backbone: PANNs CNN14 (AudioSet), used frozen.

The official PANNs checkpoint is hosted on Zenodo, which refuses downloads from
some networks, so the weights are fetched from the Hugging Face mirror
`nicofarr/panns_Cnn14` (the same Cnn14 architecture, AudioSet-trained, mAP
0.431) and loaded into the vendored architecture in `src/panns_cnn14.py`.

The app deliberately does not import the `panns_inference` package: it reads a
label csv at import time and downloads it with `wget` when it is missing, which
fails on hosts where that download is blocked. Vendoring the architecture keeps
the runtime dependency to torch and torchlibrosa, with no data files to fetch.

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
    """Make sure a torch checkpoint of the AudioSet weights exists locally."""
    import torch

    if PANNS_CKPT.is_file() and PANNS_CKPT.stat().st_size > 3e8:
        return PANNS_CKPT

    from safetensors.torch import load_file
    from urllib.request import urlretrieve

    from .panns_cnn14 import build_cnn14

    raw = Path(os.path.expanduser("~/panns_data/panns_cnn14.safetensors"))
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.is_file() or raw.stat().st_size < 3e8:
        if verbose:
            print(f"downloading {PANNS_MIRROR}")
        urlretrieve(PANNS_MIRROR, raw)
    sd = load_file(str(raw))
    # the mirror wraps the encoder in a `backbone` attribute: strip that prefix
    if all(k.startswith("backbone.") for k in sd):
        sd = {k[len("backbone."):]: v for k, v in sd.items()}
    model = build_cnn14(sd)          # raises if the checkpoint does not match
    PANNS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, PANNS_CKPT)
    if verbose:
        print(f"wrote {PANNS_CKPT} ({PANNS_CKPT.stat().st_size / 1e6:.0f} MB)")
    return PANNS_CKPT


def load_panns():
    """Frozen Cnn14 encoder in eval mode, ready for one clip at a time."""
    import torch

    from .panns_cnn14 import Cnn14

    torch.set_num_threads(1)
    model = Cnn14()
    state = torch.load(ensure_panns_checkpoint(), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def panns_embedding(y: np.ndarray, sr: int, model) -> np.ndarray:
    """2048-number embedding of one clip."""
    import librosa
    import torch

    if sr != PANNS_SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=PANNS_SR)
    batch = torch.from_numpy(np.asarray(y, dtype=np.float32)[None, :])
    with torch.no_grad():
        out = model(batch)
    return out["embedding"].numpy()[0].astype(np.float32)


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

    model = load_panns()
    t0 = time.time()
    for n, (i, path) in enumerate(todo, start=1):
        y, sr = load_audio(path)
        emb[i] = panns_embedding(y, sr, model)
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
