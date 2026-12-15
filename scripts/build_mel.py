"""Build the 64 x 128 log-mel image cache for the CNN."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_io import load_metadata
from src.deep import build_mel_images

if __name__ == "__main__":
    df = load_metadata()
    images = build_mel_images(df)
    print("images", images.shape, images.dtype)
