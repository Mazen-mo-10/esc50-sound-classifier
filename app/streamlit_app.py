"""ESC-50 Sound Lab - the Streamlit app for the 50-class sound classifier.

Every number shown here comes from `artifacts/metrics.json` and
`results/inference_benchmark.json`, which the training scripts wrote after
measuring them; nothing in the interface is typed in by hand.

Audio always goes through `src.features.prepare_audio`, the same function the
training scripts used: mono, 22.05 kHz, the first 5 seconds, peak-normalised.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACT_DIR, DURATION, MODEL_DIR, RESULTS_DIR, SR  # noqa: E402
from src.features import extract_features, prepare_audio  # noqa: E402

class ModelUnavailable(RuntimeError):
    """A model file could not be loaded on this machine."""


APP_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = APP_DIR / "samples"

st.set_page_config(page_title="ESC-50 Sound Lab", page_icon="🔊", layout="wide",
                   initial_sidebar_state="expanded")

# Column widths keep both tables inside a 1280 px window: the model name gets the
# room it needs, the measured numbers stay narrow, and the last column is never
# pushed off the right edge.
COMPARE_COLUMNS = {
    "model": st.column_config.TextColumn("model", width=290),
    "top 1": st.column_config.TextColumn("top 1", width=90),
    "conf %": st.column_config.NumberColumn("conf %", width=65, format="%.1f"),
    "2nd": st.column_config.TextColumn("2nd", width=90),
    "2nd %": st.column_config.NumberColumn("2nd %", width=65, format="%.1f"),
    "latency ms": st.column_config.NumberColumn("latency ms", width=70),
    "RAM MB": st.column_config.NumberColumn("RAM MB", width=70),
}

COMPARISON_COLUMNS = {
    "model": st.column_config.TextColumn("model", width=290),
    "family": st.column_config.TextColumn("family", width=70),
    "acc %": st.column_config.NumberColumn("acc %", width=55, format="%.1f"),
    "std %": st.column_config.NumberColumn("std %", width=50, format="%.1f"),
    "macro F1": st.column_config.NumberColumn("macro F1", width=60, format="%.3f"),
    "train s": st.column_config.NumberColumn("train s", width=55),
    "infer s": st.column_config.NumberColumn("infer s", width=60, format="%.3f"),
    "RAM MB": st.column_config.NumberColumn("RAM MB", width=65),
}

# ----------------------------------------------------------------- content
MODEL_INFO = {
    "ast": {"label": "AST (frozen) + logistic head", "metrics_name": "AST transfer (frozen encoder + logistic head)", "family": "deep",
            "blurb": "Audio Spectrogram Transformer, pretrained on AudioSet, used frozen; "
                     "a logistic regression reads its 768-number embedding."},
    "panns": {"label": "PANNs CNN14 (frozen) + logistic head", "metrics_name": "PANNs CNN14 (frozen) + logistic head", "family": "deep",
              "blurb": "PANNs CNN14, pretrained on AudioSet, used frozen; a logistic "
                       "regression reads its 2048-number embedding."},
    "svm": {"label": "SVM (RBF)", "metrics_name": "Support Vector Machine (RBF)", "family": "classical",
            "blurb": "Support vector machine with an RBF kernel on the 176 hand-crafted features."},
    "logreg": {"label": "Logistic Regression", "metrics_name": "Logistic Regression", "family": "classical",
               "blurb": "Multinomial logistic regression on the 176 hand-crafted features."},
    "rf": {"label": "Random Forest (300 trees)", "metrics_name": "Random Forest (300 trees)", "family": "classical",
           "blurb": "300 decision trees voting on the 176 hand-crafted features."},
    "cnn": {"label": "Small CNN (log-mel)", "metrics_name": "Small CNN (log-mel)", "family": "deep",
            "blurb": "Three convolution blocks trained from scratch on the 64x128 log-mel "
                     "image. No pretraining, about 27k parameters: this is the weak one, "
                     "and that is the point of showing it."},
    "knn": {"label": "K-Nearest Neighbours (k=5)", "metrics_name": "K-Nearest Neighbours (k=5)", "family": "classical",
            "blurb": "Five nearest neighbours in the standardised feature space."},
    "gnb": {"label": "Gaussian Naive Bayes", "metrics_name": "Gaussian Naive Bayes", "family": "classical",
            "blurb": "Gaussian naive Bayes on the hand-crafted features."},
}
DEEP = {"ast", "panns", "cnn"}
FEATURE_KEYS = ["ast", "panns", "svm", "logreg", "rf", "knn", "gnb"]
# the from-scratch CNN stays reproducible in the repo (results/, README appendix)
# but is not surfaced in the app
HIDDEN_MODELS = {"Small CNN (log-mel)"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1220px; }
h1, h2, h3, h4 { letter-spacing: -0.02em; font-weight: 600; }
h1 { font-size: 2.05rem; margin-bottom: .2rem; }
h2 { font-size: 1.35rem; margin-top: 2.2rem; margin-bottom: .8rem; }
h3 { font-size: 1.08rem; margin-top: 1.4rem; margin-bottom: .5rem; }
p, li { line-height: 1.65; }
code, .mono { font-family: 'JetBrains Mono', monospace; font-size: .86em; }

div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlock"] { gap: .55rem; }
div[data-testid="stHorizontalBlock"] { gap: 1.1rem; }
div[data-testid="stElementContainer"] { margin-bottom: .35rem; }
hr { margin: 1.9rem 0 1.4rem 0; border-color: rgba(255,255,255,.08); }

.card {
  background: linear-gradient(180deg, #141B2B 0%, #111726 100%);
  border: 1px solid rgba(255,255,255,.07);
  border-radius: 14px;
  padding: 1.15rem .8rem 1.25rem .8rem;
  margin: .35rem 0 1rem 0;
}
.card .label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  color: #6EE7D7; font-weight: 600; margin-bottom: .5rem; }
.card .value { font-size: 1.45rem; font-weight: 600; color: #F2F5FB; line-height: 1.15;
  white-space: nowrap; }
.card .sub { font-size: .84rem; color: #93A0BB; margin-top: .35rem; }

.pill { display: inline-block; padding: .18rem .6rem; border-radius: 999px;
  font-size: .72rem; font-weight: 600; letter-spacing: .02em; margin-right: .35rem; }
.pill-deep { background: rgba(94,234,212,.13); color: #5EEAD4; border: 1px solid rgba(94,234,212,.32); }
.pill-classical { background: rgba(129,140,248,.14); color: #A5B4FC; border: 1px solid rgba(129,140,248,.32); }

.big-pred { font-size: 1.75rem; font-weight: 600; color: #5EEAD4; }
.muted { color: #8D99B4; font-size: .86rem; line-height: 1.6; }
.team { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: .45rem .9rem; margin-top: .3rem; }
.team span { color: #E8EDF7; font-size: .95rem; }
.trace { font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: #B9C4DA;
  line-height: 1.9; }
.trace b { color: #5EEAD4; font-weight: 500; }

section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,.06); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
div[data-testid="stMetric"] { background: #141B2B; border: 1px solid rgba(255,255,255,.07);
  border-radius: 12px; padding: .85rem 1rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    metrics["models"] = {k: v for k, v in metrics["models"].items()
                         if v["name"] not in HIDDEN_MODELS}
    return metrics


@st.cache_data(show_spinner=False)
def load_clustering() -> dict:
    return json.loads((ARTIFACT_DIR / "clustering.json").read_text())


@st.cache_data(show_spinner=False)
def load_insights() -> dict:
    return json.loads((ARTIFACT_DIR / "insights.json").read_text())


@st.cache_data(show_spinner=False)
def load_labels() -> dict:
    return json.loads((ARTIFACT_DIR / "labels.json").read_text())


@st.cache_data(show_spinner=False)
def load_bench() -> dict:
    path = RESULTS_DIR / "inference_benchmark.json"
    return {b["model"]: b for b in json.loads(path.read_text())} if path.is_file() else {}


@st.cache_data(show_spinner=False)
def load_summary() -> dict:
    return json.loads((ARTIFACT_DIR / "dataset_summary.json").read_text())


@st.cache_data(show_spinner=False)
def load_umap() -> dict:
    return json.loads((ARTIFACT_DIR / "umap.json").read_text())


@st.cache_data(show_spinner=False)
def load_samples() -> list:
    return json.loads((SAMPLES_DIR / "samples.json").read_text())


def model_row(slug: str) -> dict:
    """The measured row for one model, matched by name."""
    metrics = load_metrics()["models"]
    name = MODEL_INFO[slug]["metrics_name"]
    for row in metrics.values():
        if row["name"] == name:
            return row
    raise KeyError(name)


def _guarded(label: str, loader):
    try:
        return loader()
    except Exception as exc:                      # a broken artifact must not show a traceback
        raise ModelUnavailable(
            f"{label} could not be loaded on this machine ({type(exc).__name__}). "
            f"The other models still work; this one needs its saved file to match the "
            f"installed scikit-learn version.") from exc


@st.cache_resource(show_spinner=False)
def get_classical(slug: str):
    import joblib

    return _guarded(MODEL_INFO[slug]["label"],
                    lambda: joblib.load(MODEL_DIR / f"{slug}.joblib"))


@st.cache_resource(show_spinner=False)
def get_cnn():
    import torch

    torch.set_num_threads(1)
    from src.deep import small_cnn

    def _load():
        ckpt = torch.load(MODEL_DIR / "cnn.pt", map_location="cpu", weights_only=False)
        net = small_cnn(ckpt["n_classes"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return net

    return _guarded("Small CNN (log-mel)", _load)


@st.cache_resource(show_spinner=False)
def get_ast():
    from src.deep import load_ast

    return _guarded("AST", load_ast)


@st.cache_resource(show_spinner=False)
def get_panns():
    from src.pretrained import load_panns

    return _guarded("PANNs CNN14", load_panns)


@st.cache_resource(show_spinner=False)
def get_head(slug: str):
    """The head on top of a frozen encoder, as plain numpy when it is available.

    The .npz carries the same numbers as the .joblib, so the deep path never
    depends on a pickle matching the installed scikit-learn.
    """
    import joblib

    label = f"{MODEL_INFO[slug]['label']} head"
    npz = MODEL_DIR / f"{slug}_head.npz"
    if npz.is_file():
        from src.heads import LinearHead

        return _guarded(label, lambda: LinearHead.load(npz))
    return _guarded(label, lambda: joblib.load(MODEL_DIR / f"{slug}_head.joblib"))


# --------------------------------------------------------------- audio io
def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Read uploaded or recorded bytes into a float array at its own rate."""
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(data), always_2d=False)
    return np.asarray(y, dtype=np.float32), int(sr)


def describe_raw(y: np.ndarray, sr: int) -> dict:
    return {
        "rate": sr,
        "channels": 1 if y.ndim == 1 else int(y.shape[1]),
        "seconds": float(len(y) / sr),
    }


class Clip:
    """One prepared clip plus the lazily computed things the models need."""

    def __init__(self, y: np.ndarray, sr: int, raw: dict):
        self.y, self.sr, self.raw = y, sr, raw
        self._features = None
        self._mel = None

    @property
    def features(self) -> dict:
        if self._features is None:
            self._features = extract_features(self.y, self.sr)
        return self._features

    @property
    def mel(self) -> np.ndarray:
        if self._mel is None:
            from src.deep import log_mel_image, standardise_images

            image = log_mel_image(self.y, self.sr)[None, None, :, :]
            self._mel = standardise_images(image)
        return self._mel


def make_clip(data: bytes) -> Clip:
    raw_y, raw_sr = decode_audio(data)
    y, sr = prepare_audio(raw_y, raw_sr)
    return Clip(y, sr, describe_raw(raw_y, raw_sr))


def class_names() -> list[str]:
    return load_labels()["classes"]


def probabilities(slug: str, clip: Clip) -> np.ndarray:
    """Class probabilities from one model, in the label order of labels.json."""
    if slug in ("svm", "logreg", "rf", "knn", "gnb"):
        model = get_classical(slug)
        cols = load_labels()["feature_columns"]
        x = np.array([[clip.features[c] for c in cols]], dtype=np.float64)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(x)[0]
        decision = np.atleast_2d(model.decision_function(x))[0]
        e = np.exp(decision - decision.max())
        return e / e.sum()
    if slug == "cnn":
        import torch

        with torch.no_grad():
            logits = get_cnn()(torch.from_numpy(clip.mel))
        return torch.softmax(logits, dim=1).numpy()[0]
    if slug == "ast":
        from src.deep import ast_embedding

        extractor, encoder = get_ast()
        emb = ast_embedding(clip.y, clip.sr, extractor, encoder)
        return get_head("ast").predict_proba(emb[None, :])[0]
    if slug == "panns":
        from src.pretrained import panns_embedding

        emb = panns_embedding(clip.y, clip.sr, get_panns())
        return get_head("panns").predict_proba(emb[None, :])[0]
    raise ValueError(slug)


def top_k(probs: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    names = class_names()
    order = np.argsort(probs)[::-1][:k]
    return [(names[i], float(probs[i])) for i in order]


def run_model(slug: str, clip: Clip) -> dict:
    t0 = time.time()
    base = {"slug": slug, "label": MODEL_INFO[slug]["label"],
            "family": MODEL_INFO[slug]["family"]}
    try:
        probs = probabilities(slug, clip)
    except ModelUnavailable as exc:
        return {**base, "error": str(exc), "top1": None, "top1_conf": 0.0,
                "top5": [], "latency_ms": (time.time() - t0) * 1000}
    except Exception as exc:                      # anything else, still no traceback on screen
        return {**base, "error": f"{base['label']} failed on this clip ({type(exc).__name__}).",
                "top1": None, "top1_conf": 0.0, "top5": [],
                "latency_ms": (time.time() - t0) * 1000}
    elapsed = (time.time() - t0) * 1000
    ranked = top_k(probs, 5)
    return {**base, "top1": ranked[0][0], "top1_conf": ranked[0][1], "top5": ranked,
            "latency_ms": elapsed}


# --------------------------------------------------------------- figures
PALETTE = ["#5EEAD4", "#818CF8", "#F472B6", "#FBBF24", "#34D399", "#60A5FA", "#FB7185",
           "#A78BFA", "#FCD34D", "#2DD4BF"]


def fig_waveform(raw_y: np.ndarray, raw_sr: int, window: float = DURATION) -> go.Figure:
    y = raw_y if raw_y.ndim == 1 else raw_y.mean(axis=1)
    t = np.arange(len(y)) / raw_sr
    step = max(1, len(y) // 4000)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t[::step], y=y[::step], mode="lines",
                               line=dict(color="#5EEAD4", width=1), name="waveform"))
    fig.add_vrect(x0=0, x1=min(window, float(t[-1]) if len(t) else window),
                  fillcolor="rgba(94,234,212,.10)", line_width=0)
    # the label lives in the chart title, above the plotting rectangle, so it can
    # never sit on top of the trace or run into the right frame
    fig.update_layout(height=190, margin=dict(l=8, r=8, t=42, b=8), showlegend=False,
                      title=dict(text="the 5 s the model hears", x=1, xanchor="right",
                                 font=dict(size=11, color="#5EEAD4")),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="seconds", gridcolor="rgba(255,255,255,.06)"),
                      yaxis=dict(gridcolor="rgba(255,255,255,.06)"))
    return fig


def fig_mel(clip: Clip) -> go.Figure:
    from src.deep import log_mel_image

    mel = log_mel_image(clip.y, clip.sr)
    fig = go.Figure(go.Heatmap(z=mel, colorscale="Viridis",
                               colorbar=dict(title="dB", thickness=10)))
    fig.update_layout(height=260, margin=dict(l=8, r=8, t=26, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="frames (5 s)", gridcolor="rgba(255,255,255,.05)"),
                      yaxis=dict(title="mel band", gridcolor="rgba(255,255,255,.05)"))
    return fig


def fig_top5(ranked: list[tuple[str, float]]) -> go.Figure:
    names = [n for n, _ in ranked][::-1]
    vals = [v * 100 for _, v in ranked][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                           marker=dict(color=vals, colorscale=[[0, "#1E3A5F"], [1, "#5EEAD4"]],
                                       line=dict(width=0)),
                           text=[f"{v:.1f}%" for v in vals], textposition="outside",
                           textfont=dict(color="#E8EDF7")))
    fig.update_layout(height=250, margin=dict(l=8, r=40, t=10, b=8), showlegend=False,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(range=[0, max(105, max(vals) * 1.15)],
                                 title="confidence (%)", gridcolor="rgba(255,255,255,.06)"),
                      yaxis=dict(gridcolor="rgba(0,0,0,0)"))
    return fig


def fig_confusion(model_name: str) -> go.Figure:
    row = load_metrics()["models"][model_name]
    cm = np.array(row["confusion"], dtype=float)
    names = class_names()
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig = go.Figure(go.Heatmap(z=norm, x=names, y=names, colorscale="Blues", zmin=0, zmax=1,
                               hovertemplate="true %{y}<br>predicted %{x}<br>%{z:.2f}<extra></extra>",
                               colorbar=dict(title="row share", thickness=10)))
    every_other = names[::2]
    fig.update_layout(height=780, margin=dict(l=10, r=10, t=10, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(tickmode="array", tickvals=every_other, ticktext=every_other,
                                 tickfont=dict(size=8), tickangle=-45, title="predicted",
                                 automargin=True),
                      yaxis=dict(tickmode="array", tickvals=every_other, ticktext=every_other,
                                 tickfont=dict(size=8), autorange="reversed",
                                 title="true class", automargin=True))
    return fig


def fig_fold_spread() -> go.Figure:
    models = sorted(load_metrics()["models"].values(), key=lambda m: -m["accuracy_mean"])
    fig = go.Figure()
    for i, m in enumerate(models):
        folds = [v * 100 for v in m["per_fold_accuracy"]]
        fig.add_trace(go.Box(y=folds, name=m["name"], boxpoints="all", jitter=0.4,
                             pointpos=0, marker=dict(size=6, color=PALETTE[i % len(PALETTE)]),
                             line=dict(color=PALETTE[i % len(PALETTE)]),
                             fillcolor="rgba(255,255,255,.04)", showlegend=False))
    fig.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(title="accuracy on the held-out fold (%)",
                                 gridcolor="rgba(255,255,255,.06)"),
                      xaxis=dict(tickfont=dict(size=9)))
    return fig


def fig_umap(highlight: str | None = None) -> go.Figure:
    data = load_umap()
    names = class_names()
    labels = np.array(data["label"])
    x, y = np.array(data["x"]), np.array(data["y"])
    # the AST clusters are very tight relative to a few outlying clips, so the
    # axes are clipped to the 1st-99th percentile: without it every island is a
    # dot and the map is unreadable
    x0, x1 = np.percentile(x, [1, 99])
    y0, y1 = np.percentile(y, [1, 99])
    pad_x, pad_y = (x1 - x0) * 0.06, (y1 - y0) * 0.06
    fig = go.Figure()
    for i, name in enumerate(names):
        mask = labels == i
        fig.add_trace(go.Scattergl(
            x=x[mask], y=y[mask], mode="markers", name=name,
            marker=dict(size=6, opacity=.9, color=PALETTE[i % len(PALETTE)],
                        line=dict(width=0)),
            hovertemplate=f"{name}<extra></extra>",
            visible=True if highlight in (None, name) else "legendonly",
        ))
    fig.update_layout(height=720, margin=dict(l=8, r=8, t=10, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(font=dict(size=9), itemsizing="constant",
                                  orientation="v", x=1.01, y=1, xanchor="left"),
                      xaxis=dict(title="UMAP 1", showgrid=False, zeroline=False,
                                 tickfont=dict(size=9), showline=True,
                                 linecolor="rgba(255,255,255,.18)",
                                 range=[x0 - pad_x, x1 + pad_x], scaleanchor="y", scaleratio=1),
                      yaxis=dict(title="UMAP 2", showgrid=False, zeroline=False,
                                 tickfont=dict(size=9), showline=True,
                                 linecolor="rgba(255,255,255,.18)",
                                 range=[y0 - pad_y, y1 + pad_y]))
    return fig


def fig_class_f1(model_name: str) -> go.Figure:
    row = load_metrics()["models"][model_name]
    per = sorted(row["per_class"], key=lambda r: r["f1"])
    fig = go.Figure(go.Bar(x=[r["f1"] for r in per], y=[r["class"] for r in per],
                           orientation="h",
                           marker=dict(color=[r["f1"] for r in per], cmin=0, cmax=1,
                                       colorscale=[[0.0, "#1F3B4D"], [0.5, "#2F9E8F"],
                                                   [1.0, "#5EEAD4"]])))
    fig.update_layout(height=760, margin=dict(l=8, r=8, t=10, b=8), showlegend=False,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="F1 on the pooled out-of-fold predictions", range=[0, 1],
                                 gridcolor="rgba(255,255,255,.06)"),
                      yaxis=dict(tickfont=dict(size=8)))
    return fig


# ------------------------------------------------------------------ pages
def header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.markdown(f'<p class="muted" style="margin-top:-.4rem">{subtitle}</p>', unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def page_predict() -> None:
    header("Predict a sound",
           "Upload a file or record from the microphone. The clip is prepared exactly like the "
           "training data, then every model you pick sees that same signal.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        source = st.radio("Where does the audio come from?",
                          ["Upload a file", "Record", "Random ESC-50 clip"],
                          horizontal=True, label_visibility="collapsed")
        data, filename, raw_note = None, None, ""
        if source == "Upload a file":
            up = st.file_uploader("Drop a clip", type=["wav", "mp3", "flac", "ogg", "m4a"],
                                  label_visibility="collapsed")
            if up is not None:
                data, filename = up.getvalue(), up.name
        elif source == "Record":
            rec = st.audio_input("Record up to 5 seconds", label_visibility="collapsed")
            if rec is not None:
                data, filename = rec.getvalue(), "recording.wav"
        else:
            samples = load_samples()
            if "sample_pick" not in st.session_state:
                st.session_state["sample_pick"] = random.choice(samples)
            if st.button("Another random clip", width="stretch"):
                st.session_state["sample_pick"] = random.choice(samples)
            pick = st.session_state["sample_pick"]
            data, filename = (SAMPLES_DIR / pick["file"]).read_bytes(), pick["file"]
            raw_note = f"dataset clip · true class <b>{pick['category']}</b>"

        if data is None:
            st.markdown('<div class="card"><div class="label">waiting for audio</div>'
                        '<div class="muted">A 5-second clip works best. Longer clips are cut to '
                        'their first 5 seconds, shorter ones are padded with silence, mono is taken '
                        'from stereo, and the whole clip is peak-normalised. That is what the models '
                        'were trained on.</div></div>', unsafe_allow_html=True)
            return

        clip = make_clip(data)
        st.audio(data)
        if st.button("Clear the loaded clip"):
            st.session_state.pop("predict_clip", None)
            st.rerun()
        if raw_note:
            st.markdown(f'<p class="muted">{raw_note}</p>', unsafe_allow_html=True)

        st.markdown("#### What the model actually hears")
        st.plotly_chart(fig_waveform(decode_audio(data)[0], clip.raw["rate"]),
                        width="stretch", config={"displayModeBar": False})
        st.plotly_chart(fig_mel(clip), width="stretch",
                        config={"displayModeBar": False})
        st.markdown(
            f'<div class="card"><div class="label">preprocessing</div><div class="trace">'
            f'in&nbsp;&nbsp; <b>{filename}</b> · {clip.raw["rate"]} Hz · '
            f'{clip.raw["channels"]} channel(s) · {clip.raw["seconds"]:.2f} s<br>'
            f'out <b>mono</b> · <b>{SR} Hz</b> · <b>first {DURATION:.0f} s</b> · '
            f'<b>peak-normalised</b> · {len(clip.y)} samples'
            f'</div></div>', unsafe_allow_html=True)

    with right:
        st.markdown("#### Run the models")
        primary = st.selectbox("Model", FEATURE_KEYS, index=0,
                               format_func=lambda s: MODEL_INFO[s]["label"])
        st.markdown(f'<p class="muted">{MODEL_INFO[primary]["blurb"]}</p>', unsafe_allow_html=True)
        bench = load_bench().get(primary, {})
        row = model_row(primary)
        c1, c2, c3 = st.columns(3)
        c1.markdown(card("accuracy", f"{row['accuracy_mean'] * 100:.1f}%",
                         f"± {row['accuracy_std'] * 100:.1f} over 5 folds"), unsafe_allow_html=True)
        c2.markdown(card("inference / clip",
                         f"{bench.get('seconds_per_clip', float('nan')):.2f} s",
                         "measured on one CPU core"), unsafe_allow_html=True)
        c3.markdown(card("peak RAM", f"{bench.get('peak_rss_mb', float('nan')):.0f} MB",
                         "whole process"), unsafe_allow_html=True)

        with st.spinner("running"):
            result = run_model(primary, clip)
        if result.get("error"):
            st.error(result["error"])
            st.markdown('<p class="muted">Pick another model from the list above, or use the '
                        'comparison below: the models that do load still run.</p>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="card"><div class="label">top prediction</div>'
                        f'<div class="big-pred">{result["top1"]}</div>'
                        f'<div class="sub">{result["top1_conf"] * 100:.1f}% confidence · '
                        f'{result["latency_ms"]:.0f} ms for this call (the first call for a model '
                        f'also loads it, so it reads much slower than the steady-state figure '
                        f'above)</div></div>',
                        unsafe_allow_html=True)
            st.plotly_chart(fig_top5(result["top5"]), width="stretch",
                            config={"displayModeBar": False})

        st.markdown("#### Same clip, every model")
        st.markdown('<p class="muted">Comparing models on the identical 5 seconds is the whole '
                    'point of the picker: the two pretrained encoders sit next to the classical '
                    'baselines on the very same signal.</p>',
                    unsafe_allow_html=True)
        if st.button("Compare all 7 models", width="stretch"):
            rows = []
            progress = st.progress(0.0, text="running models")
            for i, slug in enumerate(FEATURE_KEYS):
                res = run_model(slug, clip)
                b = load_bench().get(slug, {})
                if res.get("error"):
                    rows.append({"model": res["label"],
                                 "top 1": "unavailable", "conf %": None,
                                 "2nd": "-", "2nd %": None,
                                 "latency ms": None, "RAM MB": b.get("peak_rss_mb")})
                else:
                    rows.append({"model": res["label"],
                                 "top 1": res["top1"],
                                 "conf %": round(res["top1_conf"] * 100, 1),
                                 "2nd": res["top5"][1][0], "2nd %": round(res["top5"][1][1] * 100, 1),
                                 "latency ms": round(res["latency_ms"]),
                                 "RAM MB": b.get("peak_rss_mb")})
                progress.progress((i + 1) / len(FEATURE_KEYS), text=f"ran {slug}")
            progress.empty()
            st.session_state["compare_rows"] = rows
            st.session_state["compare_for"] = filename

    rows = st.session_state.get("compare_rows")
    if rows and st.session_state.get("compare_for") == filename:
        st.markdown("#### Every model on this clip")
        st.markdown('<p class="muted">The same five seconds through all seven models, with each '
                    'model\'s measured latency and peak memory. The two frozen AudioSet encoders '
                    'lead the hand-crafted features by a wide margin, which is what pretraining '
                    'buys.</p>',
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                     column_config=COMPARE_COLUMNS)
        st.markdown('<p class="muted">Gaussian NB\'s probabilities are badly calibrated, so its '
                    'confidence is not comparable to the other models; its accuracy is the second '
                    'lowest measured here.</p>', unsafe_allow_html=True)


def page_batch() -> None:
    header("Batch", "Classify many clips at once and download the results as a CSV.")
    files = st.file_uploader("Drop several clips", type=["wav", "mp3", "flac", "ogg", "m4a"],
                             accept_multiple_files=True, label_visibility="collapsed")
    left, right = st.columns([1, 1])
    with left:
        if st.button("Load 6 sample clips from the dataset", width="stretch"):
            st.session_state["batch_samples"] = sorted(random.sample(load_samples(), 6),
                                                       key=lambda r: r["file"])
    with right:
        if st.button("Clear the batch", width="stretch"):
            st.session_state.pop("batch_samples", None)
            st.session_state.pop("batch_rows", None)
    picked = st.multiselect("Models to run", FEATURE_KEYS, default=["ast"],
                            format_func=lambda s: MODEL_INFO[s]["label"])

    sources = []
    if files:
        sources = [(f.name, f.getvalue()) for f in files]
    elif st.session_state.get("batch_samples"):
        sources = [(row["file"], (SAMPLES_DIR / row["file"]).read_bytes())
                   for row in st.session_state["batch_samples"]]

    if not sources:
        st.markdown('<div class="card"><div class="label">nothing loaded yet</div>'
                    '<div class="muted">Drop files above, or load six dataset clips with one '
                    'button and run those. Each row in the CSV is one file and one model, with the '
                    'top-1 class, its confidence and the next two candidates.</div></div>',
                    unsafe_allow_html=True)
        return
    st.markdown(f'<p class="muted">{len(sources)} clip(s) loaded. Models: '
                f'{", ".join(MODEL_INFO[s]["label"] for s in picked) if picked else "none selected"}</p>',
                unsafe_allow_html=True)

    if st.button("Run batch", type="primary", disabled=not picked):
        rows, errors = [], []
        progress = st.progress(0.0, text="starting")
        for i, (name, data) in enumerate(sources):
            try:
                clip = make_clip(data)
                for slug in picked:
                    res = run_model(slug, clip)
                    if res.get("error"):
                        errors.append(f"{name} / {res['label']}: {res['error']}")
                        continue
                    rows.append({
                        "file": name,
                        "model": res["label"],
                        "top 1": res["top1"],
                        "confidence %": round(res["top1_conf"] * 100, 1),
                        "2nd": res["top5"][1][0],
                        "2nd %": round(res["top5"][1][1] * 100, 1),
                        "3rd": res["top5"][2][0],
                        "3rd %": round(res["top5"][2][1] * 100, 1),
                        "latency ms": round(res["latency_ms"]),
                    })
            except Exception as exc:
                errors.append(f"{name}: {exc}")
            progress.progress((i + 1) / len(sources), text=f"{i + 1} / {len(sources)} clips")
        progress.empty()
        st.session_state["batch_rows"] = rows
        st.session_state["batch_errors"] = errors
        st.session_state["batch_files"] = len(sources)
        st.session_state["batch_models"] = len(picked)

    rows = st.session_state.get("batch_rows", [])
    errors = st.session_state.get("batch_errors", [])
    if errors:
        st.warning("Some files could not be read: " + "; ".join(errors))
    if not rows:
        return

    table = pd.DataFrame(rows)
    st.dataframe(table, width="stretch", hide_index=True)
    summary = (table.groupby("model")
               .agg(files=("file", "count"), mean_confidence=("confidence %", "mean"))
               .reset_index())
    st.markdown("#### Per-model summary")
    st.dataframe(summary.round(2), width="stretch", hide_index=True)

    st.markdown("#### Export")
    csv = table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download all results (CSV) - {len(table)} rows",
        data=csv,
        file_name="esc50_batch_results.csv",
        mime="text/csv",
        key="batch_csv_download",
    )
    st.markdown(f'<p class="muted">{len(table)} rows from '
                f'{st.session_state.get("batch_files", 0)} clip(s) and '
                f'{st.session_state.get("batch_models", 0)} model(s). Running another batch '
                f'replaces this table and the file behind the button.</p>',
                unsafe_allow_html=True)


def page_analytics() -> None:
    header("Data and analytics",
           "The dataset and the measured behaviour of every model, read from "
           "artifacts/metrics.json. Nothing here needs a build step.")
    summary = load_summary()
    metrics = load_metrics()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("clips", f"{summary['clips']:,}", "all 5 s, 44.1 kHz source"),
                unsafe_allow_html=True)
    c2.markdown(card("classes", summary["classes"], "40 clips each"), unsafe_allow_html=True)
    c3.markdown(card("folds", len(summary["folds"]), "official ESC-50 split"), unsafe_allow_html=True)
    fam = {}
    for row in metrics["models"].values():
        fam[row["kind"]] = fam.get(row["kind"], 0) + 1
    c4.markdown(card("models measured", len(metrics["models"]),
                     ", ".join(f"{v} {k}" for k, v in sorted(fam.items()))),
                unsafe_allow_html=True)

    st.markdown("#### Class balance")
    names = class_names()
    fig = go.Figure(go.Bar(x=names, y=[40] * len(names), marker_color="#5EEAD4"))
    fig.update_layout(height=280, margin=dict(l=8, r=8, t=10, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(tickangle=-60, tickfont=dict(size=8)),
                      yaxis=dict(title="clips", gridcolor="rgba(255,255,255,.06)"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">Perfectly balanced by construction: 40 clips for each of the 50 '
                'classes, split into five folds of 400 clips, 8 clips per class per fold.</p>',
                unsafe_allow_html=True)

    st.markdown("#### Which classes are hard")
    chosen = st.selectbox("Model", [m["name"] for m in sorted(metrics["models"].values(),
                                                             key=lambda r: -r["accuracy_mean"])],
                          key="analytics_model")
    per = sorted(metrics["models"][chosen]["per_class"], key=lambda r: -r["f1"])
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.markdown('<p class="muted">Easiest five</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(per[:5])[["class", "precision", "recall", "f1"]].round(3),
                     width="stretch", hide_index=True)
        st.markdown('<p class="muted">Hardest five</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(per[-5:])[["class", "precision", "recall", "f1"]].round(3),
                     width="stretch", hide_index=True)
    with b:
        st.plotly_chart(fig_class_f1(chosen), width="stretch",
                        config={"displayModeBar": False})

    insights = load_insights()
    st.markdown("#### What the sounds look like, class by class")
    st.markdown('<p class="muted">Mean log-mel band energy for every class, averaged over its 40 '
                'clips. Bright rows are classes with energy in those bands; the shape is what the '
                'classical models see first.</p>', unsafe_allow_html=True)
    fig_spec = go.Figure(go.Heatmap(
        z=[row["mean"] for row in insights["spectra"]],
        x=insights["mel_bands"], y=[row["class"] for row in insights["spectra"]],
        colorscale="Viridis", colorbar=dict(title="dB", thickness=10),
        hovertemplate="%{y}<br>band %{x}: %{z:.0f} dB<extra></extra>"))
    fig_spec.update_layout(height=620, margin=dict(l=8, r=8, t=10, b=8),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           xaxis=dict(title="mel band", tickfont=dict(size=8)),
                           yaxis=dict(tickfont=dict(size=8), autorange="reversed"))
    st.plotly_chart(fig_spec, width="stretch", config={"displayModeBar": False})

    st.markdown("#### What the random forest leans on")
    imp = insights["importance"]
    fig_imp = go.Figure(go.Bar(x=[i["importance"] for i in imp][::-1],
                               y=[i["feature"] for i in imp][::-1], orientation="h",
                               marker_color="#818CF8"))
    fig_imp.update_layout(height=460, margin=dict(l=8, r=8, t=10, b=8), showlegend=False,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(title="importance", gridcolor="rgba(255,255,255,.06)"),
                          yaxis=dict(tickfont=dict(size=9)))
    st.plotly_chart(fig_imp, width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">The twenty most used features of the random forest, measured on '
                'the model trained on all 2000 clips. Spectral flux and loudness measures carry '
                'much of the signal, which matches how much the classical models struggle with '
                'classes that differ mainly in pitch.</p>', unsafe_allow_html=True)


def page_comparison() -> None:
    header("Model comparison",
           "Every model was scored the same way: fitted on four official folds, predicted on the "
           "fifth, so each clip is predicted once by a model that never saw it.")
    metrics = load_metrics()
    bench = load_bench()
    rows = []
    for row in sorted(metrics["models"].values(), key=lambda r: -r["accuracy_mean"]):
        slug = next((s for s in FEATURE_KEYS if MODEL_INFO[s]["metrics_name"] == row["name"]), None)
        b = bench.get(slug, {}) if slug else {}
        rows.append({
            "model": row["name"],
            "family": row["kind"],
            "acc %": round(row["accuracy_mean"] * 100, 1),
            "std %": round(row["accuracy_std"] * 100, 1),
            "macro F1": round(row["f1_macro_mean"], 3),
            "train s": round(row["runtime_s"]),
            "infer s": b.get("seconds_per_clip"),
            "RAM MB": b.get("peak_rss_mb"),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True,
                 column_config=COMPARISON_COLUMNS)
    st.markdown('<p class="muted">Training time for the two frozen encoders is the head only; '
                'their embeddings were computed once (about 80 minutes for AST, 14 minutes for '
                'PANNs on one CPU core) and cached. Inference time and RAM were measured per model '
                'on this machine.</p>', unsafe_allow_html=True)

    st.markdown("#### Accuracy across the five folds")
    st.plotly_chart(fig_fold_spread(), width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">Each dot is one fold. The spread matters: a model whose folds '
                'swing by ten points is less trustworthy than one whose folds sit together.</p>',
                unsafe_allow_html=True)

    st.markdown("#### Confusion matrix")
    chosen = st.selectbox("Model", [m["name"] for m in sorted(metrics["models"].values(),
                                                             key=lambda r: -r["accuracy_mean"])],
                          key="cm_model")
    st.plotly_chart(fig_confusion(chosen), width="stretch",
                    config={"displayModeBar": False})
    st.markdown('<p class="muted">Rows are the true class, columns the prediction, each row '
                'normalised by its own total. The diagonal is what the model gets right.</p>',
                unsafe_allow_html=True)


def page_embedding() -> None:
    header("Embedding map",
           "The 2000 clips placed by UMAP on their AST embeddings. Clips of the same class "
           "landing together is the visual reason the pretrained encoder transfers so well.")
    data = load_umap()
    st.markdown(f'<p class="muted">{data["method"]}. Precomputed and shipped as a small array, so '
                f'this page opens instantly.</p>', unsafe_allow_html=True)
    highlight = st.selectbox("Highlight a class", ["none"] + class_names())
    st.plotly_chart(fig_umap(None if highlight == "none" else highlight),
                    width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">Click a class in the legend to isolate it. Tight islands are '
                'classes the encoder already separates; overlapping clouds are the confusions you '
                'can also see in the confusion matrix. The axes are clipped to the 1st-99th '
                'percentile so the tight clusters stay visible next to a few outlying clips.</p>',
                unsafe_allow_html=True)


def page_clustering() -> None:
    header("Clustering",
           "k-means on the hand-crafted features, with no labels involved, then compared against "
           "the true classes. This is the unsupervised view: what the features group into on "
           "their own.")
    data = load_clustering()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("silhouette", f"{data['silhouette']:.3f}",
                     "how tight and separated the clusters are"), unsafe_allow_html=True)
    c2.markdown(card("adjusted Rand", f"{data['ari']:.3f}",
                     "1.0 would mean the clusters are the classes"), unsafe_allow_html=True)
    c3.markdown(card("normalised MI", f"{data['nmi']:.3f}",
                     "how much class information the clusters carry"), unsafe_allow_html=True)
    c4.markdown(card("purity", f"{data['purity'] * 100:.1f}%",
                     "clips that fall in a cluster led by their own class"), unsafe_allow_html=True)
    st.markdown(
        '<div class="card"><div class="label">what this says</div>'
        '<div class="muted" style="line-height:1.75">The features do not fall into 50 clean '
        'islands on their own. A silhouette of '
        f'{data["silhouette"]:.3f} is close to zero, and purity of {data["purity"] * 100:.0f}% '
        'means most clusters are a mix of several classes. That is the honest result and it is '
        'why the project is supervised: the same 176 numbers that cluster weakly reach 60% '
        'accuracy once a model is told which class each clip belongs to. The embedding map page '
        'shows the opposite picture from the pretrained encoder, where the classes do separate.'
        '</div></div>', unsafe_allow_html=True)

    st.markdown("#### The 2000 clips in the space of their features")
    colour_by = st.radio("Colour the points by", ["cluster (k-means)", "true class"],
                         horizontal=True, label_visibility="collapsed")
    groups = data["cluster"] if colour_by.startswith("cluster") else data["label"]
    names = class_names()
    x, y = np.array(data["x"]), np.array(data["y"])
    fig = go.Figure()
    for g in sorted(set(groups)):
        mask = np.array(groups) == g
        label = f"cluster {g}" if colour_by.startswith("cluster") else names[g]
        fig.add_trace(go.Scattergl(
            x=x[mask], y=y[mask], mode="markers", name=label,
            marker=dict(size=4, opacity=.8, color=PALETTE[g % len(PALETTE)], line=dict(width=0)),
            hovertemplate=f"{label}<extra></extra>",
        ))
    fig.update_layout(height=560, margin=dict(l=8, r=8, t=10, b=8),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(font=dict(size=8), itemsizing="constant",
                                  orientation="v", x=1.01, y=1, xanchor="left"),
                      xaxis=dict(title=f"PC1 ({data['explained_variance'][0] * 100:.0f}% of variance)",
                                 gridcolor="rgba(255,255,255,.05)"),
                      yaxis=dict(title=f"PC2 ({data['explained_variance'][1] * 100:.0f}% of variance)",
                                 gridcolor="rgba(255,255,255,.05)"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">Two principal components keep '
                f'{(sum(data["explained_variance"]) * 100):.0f}% of the variance, so this is a '
                'flattened view of a 176-dimensional space; clusters that look mixed here are '
                'genuinely mixed.</p>', unsafe_allow_html=True)

    st.markdown("#### Choosing k")
    diag = data["diagnostics"]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=[d["k"] for d in diag], y=[d["inertia"] for d in diag],
                              mode="lines+markers", name="inertia (lower is tighter)",
                              line=dict(color="#818CF8")))
    fig2.add_trace(go.Scatter(x=[d["k"] for d in diag], y=[d["silhouette"] for d in diag],
                              mode="lines+markers", name="silhouette",
                              line=dict(color="#5EEAD4"), yaxis="y2"))
    fig2.update_layout(height=340, margin=dict(l=8, r=8, t=10, b=8),
                       plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       legend=dict(font=dict(size=10)),
                       xaxis=dict(title="k (number of clusters)", gridcolor="rgba(255,255,255,.06)"),
                       yaxis=dict(title="inertia", gridcolor="rgba(255,255,255,.06)"),
                       yaxis2=dict(title="silhouette", overlaying="y", side="right",
                                   showgrid=False))
    st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
    st.markdown('<p class="muted">Inertia always falls as k grows, so it cannot pick k by itself. '
                'The silhouette peaks at a handful of broad clusters and slides towards zero by '
                'k=50, which is the same message as the cards above: the features support a few '
                'rough groupings, not fifty clean ones.</p>', unsafe_allow_html=True)

    st.markdown("#### What each cluster is made of")
    comp = sorted(data["compositions"], key=lambda c: -c["size"])
    rows = []
    for c in comp[:20]:
        top = c["top"][0] if c["top"] else None
        rows.append({
            "cluster": c["cluster"],
            "clips": c["size"],
            "leading class": top["class"] if top else "-",
            "share of cluster": f"{top['share'] * 100:.0f}%" if top else "-",
            "also contains": ", ".join(f"{t['class']} ({t['count']})" for t in c["top"][1:]) or "-",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown('<p class="muted">The twenty largest clusters, with the classes that dominate '
                'them. A cluster whose leading class holds most of its clips is a class the '
                'features already isolate; a cluster split evenly between three classes is a set '
                'of sounds that sound alike to this representation.</p>', unsafe_allow_html=True)


def page_about() -> None:
    header("About", "Fifty-class environmental sound classification on the full ESC-50 dataset.")
    metrics = load_metrics()
    st.markdown(
        '<div class="card"><div class="label">what this is</div>'
        '<div style="color:#E8EDF9;line-height:1.75">A pattern-recognition project that classifies '
        '5-second environmental recordings into 50 classes, from <i>dog</i> and <i>rain</i> to '
        '<i>chainsaw</i> and <i>church bells</i>. It compares five classical classifiers on '
        'hand-crafted audio features with two deep models pretrained on AudioSet and used frozen. '
        'Every number on this site was measured on the official five folds of ESC-50.'
        '</div></div>', unsafe_allow_html=True)

    st.markdown("#### Measured results")
    rows = [{"model": r["name"], "family": r["kind"],
             "accuracy": f"{r['accuracy_mean'] * 100:.1f}% ± {r['accuracy_std'] * 100:.1f}",
             "macro F1": round(r["f1_macro_mean"], 3)}
            for r in sorted(metrics["models"].values(), key=lambda r: -r["accuracy_mean"])]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown(
        '<div class="card"><div class="label">read this before quoting the numbers</div>'
        '<div class="muted" style="line-height:1.75">'
        'The two pretrained encoders were trained on AudioSet, which contains most of the ESC-50 '
        'classes and is built from YouTube audio while ESC-50 comes from Freesound. Overlap with '
        'their pretraining data was not checked, so <b>the two deep scores are upper bounds</b>, '
        'not a clean measure of generalisation. What they buy over the hand-crafted features is '
        'the point of the comparison: 95% against 60% on the same clips and the same folds.'
        '</div></div>', unsafe_allow_html=True)

    st.markdown("#### Team")
    names = ["Mazen Mohamed Ali", "Anas Mohamed Ibrahim", "Abdelrahman Samy Abdellatif",
             "Youssef Hany Mohamed", "Shady Ibrahim Attaallah", "Abdullah Haitham Mostafa",
             "Ali Sayed Mohamed", "Ali Nagy Ali", "Youssef Mohamed Reda",
             "Amr Abdullah Abdeltawab"]
    st.markdown('<div class="card"><div class="team">'
                + "".join(f"<span>{n}</span>" for n in names) + "</div></div>",
                unsafe_allow_html=True)
    st.markdown('<p class="muted">Supervisor: Dr. Mina · Teaching assistant: Dr. Marco</p>',
                unsafe_allow_html=True)

    st.markdown("#### How it was built")
    st.markdown(
        '<div class="card"><div class="muted" style="line-height:1.85">'
        '<b>Data.</b> ESC-50 from <span class="mono">github.com/karolpiczak/ESC-50</span>: '
        '2000 clips, 50 classes, 40 per class, with the official metadata that carries the five '
        'folds. The audio is not in the repository; <span class="mono">scripts/download_data.py</span> '
        'fetches it.<br><br>'
        '<b>Signal.</b> Every clip becomes mono, 22.05 kHz, the first 5 seconds, peak-normalised. '
        'The app calls the same <span class="mono">prepare_audio</span> function the training '
        'scripts called, which is why an uploaded clip is treated like a dataset clip.<br><br>'
        '<b>Classical models.</b> 176 hand-crafted features per clip: 40 log-mel band means and '
        'standard deviations, 20 MFCCs and 20 delta-MFCCs with their deviations, six spectral '
        'descriptors, spectral flux and two quality measures. Standardisation is fitted inside each '
        'training fold only.<br><br>'
        '<b>Deep models.</b> The frozen AST and PANNs CNN14 encoders, each with a logistic '
        'regression trained on its embeddings.<br><br>'
        '<b>Protocol.</b> Official folds 1-5, out-of-fold predictions, identical for every model, '
        'so the comparison is fair.'
        '</div></div>', unsafe_allow_html=True)

    st.markdown("#### Reproducing it")
    st.code("""python scripts/download_data.py     # ESC-50, 2000 clips + official metadata
python scripts/build_features.py   # 176 features per clip
python scripts/build_mel.py        # log-mel images for the CNN
python scripts/train_classical.py  # kNN, logistic regression, SVM, random forest, naive Bayes
python scripts/extract_ast.py      # frozen AST embeddings
python scripts/train_ast_head.py   # head on the AST embeddings
python scripts/extract_panns.py    # frozen PANNs CNN14 embeddings
python scripts/train_panns_head.py # head on the PANNs embeddings
python scripts/make_metrics.py     # merges everything into artifacts/metrics.json""",
             language="bash")
    st.markdown('<p class="muted">Dataset licence: ESC-50 is released under CC BY-NC 3.0 by '
                'Karol J. Piczak. The 50 sample clips shipped with the app come from that dataset '
                'and carry the same licence.</p>', unsafe_allow_html=True)


PAGES = {
    "Predict": page_predict,
    "Batch": page_batch,
    "Data and analytics": page_analytics,
    "Clustering": page_clustering,
    "Model comparison": page_comparison,
    "Embedding map": page_embedding,
    "About": page_about,
}


def main() -> None:
    st.sidebar.markdown('<div style="font-size:1.15rem;font-weight:600;letter-spacing:-.02em">'
                        'ESC-50 Sound Lab</div>'
                        '<div class="muted" style="margin-bottom:1.1rem">50 classes · 2000 clips · '
                        '7 models</div>', unsafe_allow_html=True)
    requested = st.query_params.get("page")
    default = list(PAGES).index(requested) if requested in PAGES else 0
    choice = st.sidebar.radio("Page", list(PAGES), index=default, label_visibility="collapsed")
    st.sidebar.markdown('<hr style="margin:1.2rem 0">', unsafe_allow_html=True)
    metrics = load_metrics()
    best = max(metrics["models"].values(), key=lambda r: r["accuracy_mean"])
    st.sidebar.markdown(
        f'<div class="muted">Best measured model<br><span style="color:#5EEAD4;font-size:1rem;'
        f'font-weight:600">{best["name"]}</span><br>{best["accuracy_mean"] * 100:.1f}% '
        f'± {best["accuracy_std"] * 100:.1f} on the five official folds</div>',
        unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="muted" style="margin-top:1.2rem">Audio: mono, 22.05 kHz, first 5 s, '
        'peak-normalised, the same preparation as training.</div>', unsafe_allow_html=True)
    PAGES[choice]()


main()
