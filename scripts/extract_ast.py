"""Extract frozen AST embeddings for all 2000 ESC-50 clips (resumable)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_io import load_metadata
from src.deep import build_ast_embeddings

if __name__ == "__main__":
    df = load_metadata()
    emb = build_ast_embeddings(df)
    print("embeddings", emb.shape, emb.dtype, float(emb.std()))
