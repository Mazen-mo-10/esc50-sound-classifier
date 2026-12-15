"""Deep-learning side of the project: a small CNN on log-mel images and the
pretrained Audio Spectrogram Transformer (AST) used as a frozen feature
extractor.

Both see exactly the same 5 s clip as the hand-crafted features: mono,
22.05 kHz, peak-normalised (`src.features.load_audio`). The CNNs get a
64 x 128 log-mel image of it; AST gets the same signal resampled to the
16 kHz it was pretrained on, zero-padded to its expected 10 s window.

Everything here is written to run on one CPU core, so AST stays frozen (only
a small head on top of its 768-number embedding is trained) and the CNN is
deliberately small.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (AST_CACHE, AST_NAME, AST_PROGRESS, MEL_CACHE, N_CLASSES,
                     N_FRAMES_IMAGE, N_MELS_IMAGE, SR)
from .features import load_audio

AST_SR = 16_000
AST_SECONDS = 10.0          # the window AST was pretrained on


# ------------------------------------------------------------ log-mel images
def log_mel_image(y: np.ndarray, sr: int = SR, n_frames: int = N_FRAMES_IMAGE,
                  n_mels: int = N_MELS_IMAGE) -> np.ndarray:
    """The 64 x 128 log-mel image a CNN sees for one clip."""
    import librosa

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)
    mel = librosa.power_to_db(mel, ref=np.max)
    idx = np.linspace(0, mel.shape[1] - 1, n_frames).astype(int)
    return mel[:, idx].astype(np.float32)


def standardise_images(images: np.ndarray) -> np.ndarray:
    """Scale every image on its own: mean 0, std 1 inside that clip."""
    mean = images.mean(axis=(2, 3), keepdims=True)
    std = images.std(axis=(2, 3), keepdims=True)
    return ((images - mean) / (std + 1e-5)).astype(np.float32)


def build_mel_images(df: pd.DataFrame, cache_path: Path = MEL_CACHE,
                     force: bool = False, verbose: bool = True) -> np.ndarray:
    """(n, 1, 64, 128) float32 images, each standardised on its own."""
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        images = np.load(cache_path)
        if images.shape[0] == len(df):
            if verbose:
                print(f"loaded {images.shape[0]} cached log-mel images from {cache_path.name}")
            return images
    t0 = time.time()
    images = np.empty((len(df), 1, N_MELS_IMAGE, N_FRAMES_IMAGE), dtype=np.float32)
    for i, path in enumerate(df["path"]):
        y, sr = load_audio(path)
        images[i, 0] = log_mel_image(y, sr)
        if verbose and (i + 1) % 250 == 0:
            print(f"  mel {i + 1}/{len(df)} ({time.time() - t0:.0f} s)", flush=True)
    images = standardise_images(images)
    np.save(cache_path, images)
    if verbose:
        print(f"computed {len(images)} log-mel images in {time.time() - t0:.0f} s -> {cache_path.name}")
    return images


# ---------------------------------------------------------------------- AST
def load_ast():
    """Frozen AST encoder + its feature extractor."""
    import torch
    from transformers import ASTFeatureExtractor, ASTModel

    torch.set_num_threads(1)
    extractor = ASTFeatureExtractor.from_pretrained(AST_NAME)
    model = ASTModel.from_pretrained(AST_NAME).eval()
    return extractor, model


def ast_input(audio_16k: np.ndarray, extractor):
    """Zero-pad a 5 s 16 kHz clip to the 10 s window AST expects."""
    import numpy as np

    target = int(AST_SR * AST_SECONDS)
    if len(audio_16k) >= target:
        audio_16k = audio_16k[:target]
    else:
        audio_16k = np.pad(audio_16k, (0, target - len(audio_16k)))
    return extractor(audio_16k, sampling_rate=AST_SR, return_tensors="pt")


def ast_embedding(y: np.ndarray, sr: int, extractor, model) -> np.ndarray:
    """Mean-pooled 768-number embedding of one clip (last hidden state)."""
    import librosa
    import torch

    if sr != AST_SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=AST_SR)
    inputs = ast_input(y, extractor)
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state.mean(dim=1)[0].numpy().astype(np.float32)


def build_ast_embeddings(df: pd.DataFrame, cache_path: Path = AST_CACHE,
                         progress_path: Path = AST_PROGRESS, verbose: bool = True) -> np.ndarray:
    """Resumable AST embedding pass over the whole dataset.

    Progress is checkpointed every chunk, so an interrupted run continues where
    it stopped instead of recomputing hours of forward passes.
    """
    import json

    cache_path, progress_path = Path(cache_path), Path(progress_path)
    done: list[str] = []
    if progress_path.is_file() and cache_path.is_file():
        done = json.loads(progress_path.read_text())["done"]
        emb = np.load(cache_path)
        if emb.shape[0] != len(df):
            done = []
    if not done:
        emb = np.zeros((len(df), 768), dtype=np.float32)

    todo = [(i, p) for i, p in enumerate(df["path"]) if df["filename"].iloc[i] not in set(done)]
    if not todo:
        if verbose:
            print(f"all {len(df)} AST embeddings already cached in {cache_path.name}")
        return emb

    extractor, model = load_ast()
    t0 = time.time()
    for n, (i, path) in enumerate(todo, start=1):
        y, sr = load_audio(path)
        emb[i] = ast_embedding(y, sr, extractor, model)
        done.append(df["filename"].iloc[i])
        if n % 25 == 0 or n == len(todo):
            np.save(cache_path, emb)
            progress_path.write_text(json.dumps({"done": done}))
            rate = (time.time() - t0) / n
            print(f"  ast {len(done)}/{len(df)}  {rate:.2f} s/clip  "
                  f"eta {rate * (len(todo) - n) / 60:.0f} min", flush=True)
    np.save(cache_path, emb)
    progress_path.write_text(json.dumps({"done": done}))
    if verbose:
        print(f"AST embeddings ready: {emb.shape} -> {cache_path.name}")
    return emb


# ------------------------------------------------------------------- models
def small_cnn(n_classes: int = N_CLASSES):
    """Three convolution blocks on the 64 x 128 log-mel image (~25k params)."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n_classes))


def augment_batch(x):
    """Random time shift, noise, gain and time masking (train batches only)."""
    import torch

    x = torch.roll(x, int(torch.randint(-20, 21, (1,))), dims=-1)
    x = x + 0.1 * torch.randn_like(x)
    x = x * (1 + 0.2 * torch.randn(x.shape[0], 1, 1, 1))
    keep = (torch.rand(x.shape[0], 1, 1, x.shape[-1]) > 0.15).float()
    return x * keep


def train_cnn(images: np.ndarray, labels: np.ndarray, train_idx, val_idx=None,
              epochs: int = 40, batch_size: int = 32, lr: float = 1e-3,
              augment: bool = True, seed: int = 42, verbose: bool = True):
    """Train the small CNN from scratch on a subset; returns (model, history)."""
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xt = torch.from_numpy(images[train_idx])
    yt = torch.from_numpy(labels[train_idx].astype(np.int64))
    xv = torch.from_numpy(images[val_idx]) if val_idx is not None else None
    yv = torch.from_numpy(labels[val_idx].astype(np.int64)) if val_idx is not None else None

    model = small_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    n = len(xt)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = torch.from_numpy(order[start:start + batch_size])
            xb, yb = xt[idx], yt[idx]
            if augment:
                xb = augment_batch(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        rec = {"epoch": epoch, "train_loss": total / n}
        if xv is not None:
            model.eval()
            with torch.no_grad():
                pred = model(xv).argmax(1)
                rec["val_accuracy"] = float((pred == yv).float().mean())
        history.append(rec)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            extra = f"  val {rec['val_accuracy']:.3f}" if "val_accuracy" in rec else ""
            print(f"    epoch {epoch:2d}  loss {rec['train_loss']:.3f}{extra}", flush=True)
    return model, history


def cnn_predict(model, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            xb = torch.from_numpy(images[start:start + batch_size])
            out.append(model(xb).argmax(1).numpy())
    return np.concatenate(out)


def cnn_probabilities(model, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            xb = torch.from_numpy(images[start:start + batch_size])
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out)
