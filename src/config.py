"""Central configuration for the ESC-50 sound classification project.

Every module and the Streamlit app read their paths and audio parameters from
here, so the training scripts and the dashboard can never drift apart.
"""
from __future__ import annotations

import os
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
# the 2000 ESC-50 clips live here; the folder can be moved and pointed to with
# the ESC50_AUDIO_DIR environment variable, since the audio is not committed
AUDIO_DIR = Path(os.environ.get("ESC50_AUDIO_DIR", DATA_DIR / "audio"))
META_CSV = Path(os.environ.get("ESC50_META_CSV", DATA_DIR / "meta" / "esc50.csv"))
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

for _d in (PROCESSED_DIR, ARTIFACT_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

FEATURES_CSV = PROCESSED_DIR / "esc50_features.csv"
MEL_CACHE = PROCESSED_DIR / "mel_images.npy"
AST_CACHE = PROCESSED_DIR / "ast_embeddings.npy"
AST_PROGRESS = PROCESSED_DIR / "ast_embeddings_progress.json"
LABELS_JSON = ARTIFACT_DIR / "labels.json"
METRICS_JSON = ARTIFACT_DIR / "metrics.json"

# ------------------------------------------------------- audio / features
SR = 22_050          # working sample rate (clips are 44.1 kHz, 5 s)
DURATION = 5.0       # every ESC-50 clip is exactly 5 seconds
N_MELS = 40          # mel bands used for the hand-crafted log-mel summary
N_MFCC = 20          # cepstral coefficients

# image the CNNs see
N_MELS_IMAGE = 64
N_FRAMES_IMAGE = 128

# ------------------------------------------------------------- experiment
SEED = 42
N_FOLDS = 5          # the five official ESC-50 folds
N_CLASSES = 50

# dataset source, used by the download script and the README
DATASET_URL = "https://github.com/karolpiczak/ESC-50"
DATASET_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
AST_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

META_COLUMNS = {"filename", "fold", "target", "category", "esc10", "src_file", "take"}
