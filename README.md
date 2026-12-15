# ESC-50 Sound Lab

Fifty-class environmental sound classification on the full ESC-50 dataset
(2000 clips, 50 classes, 5-second recordings), with a
Streamlit app that classifies an uploaded clip, a recorded one or a random dataset
sample, and compares seven models on the same audio.

Live app: <https://esc50-sound-classifier.streamlit.app>

![The deployed app on the Predict page: a dataset clip loaded, the waveform it hears, the model's metrics and the top prediction](docs/deployed.png)

The screenshot above is the deployed app, not a local run.

Pages: **Predict** (upload, microphone, random dataset clip) · **Batch** (files or six dataset
clips at once, CSV out) · **Data and analytics** · **Clustering** · **Model comparison** ·
**Embedding map** · **About**.

## What is in here

| part | what it does |
|---|---|
| `app/streamlit_app.py` | the whole app: upload, microphone recording, batch CSV, analytics, comparison, embedding map, about |
| `app/samples/` | 50 clips, one per class, so "try a random clip" needs no dataset download |
| `src/` | audio preparation, the 176 hand-crafted features, the log-mel images, the AST and PANNs wrappers, scoring |
| `scripts/` | one script per stage: download, features, mel images, training, metrics, benchmark, README |
| `artifacts/` | the models the app loads and `metrics.json`, which holds every number the interface shows |
| `results/` | the per-model cross-validation output and the inference benchmark |

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py      # only needed to retrain; the app runs without it
streamlit run app/streamlit_app.py
```

The app needs no dataset and no build step: it reads `artifacts/metrics.json`,
`artifacts/labels.json`, `artifacts/dataset_summary.json`, `artifacts/umap.json`,
`artifacts/models/*` and `results/inference_benchmark.json`, all of which are in the
repository. The two pretrained encoders are fetched on first use and cached by
Streamlit (`st.cache_resource`), so the classical models stay usable without torch.

## Dataset

ESC-50, from the dataset's own repository:
<https://github.com/karolpiczak/ESC-50> (archive of `master`, 616 MB).
2000 clips, 50 classes,
40 clips per class, and the official metadata `meta/esc50.csv`
with the five predefined folds (fold 1: 400 clips, fold 2: 400 clips, fold 3: 400 clips, fold 4: 400 clips, fold 5: 400 clips).

The full 2000-clip dataset is not committed. `scripts/download_data.py` fetches it:

```bash
python scripts/download_data.py          # ~616 MB, writes data/audio + data/meta/esc50.csv
```

What is committed is the official metadata in `data/meta/esc50.csv` and the 50 sample
clips in `app/samples/`, one per class, so the app's random-clip and batch pages run
without the dataset.

Licence: ESC-50 is released under CC BY-NC 3.0 by Karol J. Piczak. The 50 sample
clips in `app/samples/` come from it and carry the same licence.

## Signal

Every clip, whether it comes from the dataset, an upload or the microphone, goes
through one function, `src.features.prepare_audio`: mono, resampled to 22.05 kHz,
cut to the first 5 seconds (zero-padded when shorter), peak-normalised. The training
scripts and the app call the same function, which is why an uploaded mp3 is treated
exactly like a dataset clip. The app shows that preparation on the Predict page,
along with the waveform (with the 5 s window marked) and the log-mel spectrogram.

## Protocol

Official ESC-50 folds 1-5; each model is fitted on four folds and scored on the fifth, so every clip is predicted once by a model that never saw it; accuracy is the mean +/- std over the five folds and the per-class report comes from the pooled out-of-fold predictions.

## Results

| model | family | accuracy | std | macro F1 | training time | inference / clip | peak RAM |
|---|---|---|---|---|---|---|---|
| AST transfer (frozen encoder + logistic head) | deep | 95.3% | ± 1.8 | 0.951 | 2 s | 2.22 s | 983 MB |
| PANNs CNN14 (frozen) + logistic head | deep | 91.6% | ± 1.6 | 0.914 | 6 s | 0.41 s | 1109 MB |
| Support Vector Machine (RBF) | classical | 60.1% | ± 2.2 | 0.588 | 10 s | < 0.01 s | 496 MB |
| Logistic Regression | classical | 59.9% | ± 3.3 | 0.591 | 6 s | < 0.01 s | 451 MB |
| Random Forest (300 trees) | classical | 55.5% | ± 1.5 | 0.524 | 47 s | 0.01 s | 759 MB |
| Gaussian Naive Bayes | classical | 41.0% | ± 2.3 | 0.368 | 0 s | < 0.01 s | 443 MB |
| K-Nearest Neighbours (k=5) | classical | 40.8% | ± 1.4 | 0.385 | 0 s | < 0.01 s | 456 MB |

Gaussian NB's probabilities are badly calibrated, so its confidence is not comparable to the
other models; its accuracy is the second lowest measured here.

Peak RAM is the whole-process peak measured on one clip at a time, and it includes
about 440 MB of Python, numpy, librosa and scikit-learn baseline that every model
pays. Both pretrained encoders end up around 1 GB; the classical models and the
small CNN stay under 800 MB. Streamlit Community Cloud allows 690 MB to 2.7 GB per
app, so the deep models fit, but load one at a time with `st.cache_resource` rather
than all at once.

Training time for the two frozen encoders is the head only. Their embeddings were
computed once (about 80 minutes for AST at 1.8-3.0 s per clip, 14 minutes for PANNs
at 0.42 s per clip on one CPU core) and cached under `data/processed/`, which is not
committed.

An eighth model, a small CNN trained from scratch on the log-mel images, was trained and
measured but is not part of the app comparison; its numbers are in the appendix.

## Artifacts

| file | size |
|---|---|
| artifacts/models/ast_head.joblib | 0.31 MB |
| artifacts/models/ast_head.npz | 0.31 MB |
| artifacts/models/cnn.pt | 0.11 MB |
| artifacts/models/gnb.joblib | 0.14 MB |
| artifacts/models/knn.joblib | 2.72 MB |
| artifacts/models/logreg.joblib | 0.07 MB |
| artifacts/models/panns_head.joblib | 0.62 MB |
| artifacts/models/panns_head.npz | 0.60 MB |
| artifacts/models/rf.joblib | 11.59 MB |
| artifacts/models/svm.joblib | 3.50 MB |
| artifacts/labels.json | 0.00 MB |

`artifacts/metrics.json` is the single source of every number in the app: per-fold
accuracy, per-class precision/recall/F1 and the full confusion matrix for all seven
models in the app, and for the baseline in the appendix. Nothing in the interface is typed in by hand.

## Reproduce the numbers

```bash
python scripts/download_data.py        # dataset
python scripts/build_features.py       # 176 hand-crafted features per clip
python scripts/build_mel.py            # 64 x 128 log-mel images for the CNN
python scripts/train_classical.py      # kNN, logistic regression, SVM, random forest, naive Bayes
python scripts/train_cnn.py            # small CNN, 5 folds + full-data model
python scripts/extract_ast.py          # frozen AST embeddings (CPU: ~1.8 s per clip)
python scripts/train_ast_head.py       # head on the AST embeddings
python scripts/extract_panns.py        # frozen PANNs CNN14 embeddings
python scripts/train_panns_head.py     # head on the PANNs embeddings
python scripts/export_heads.py         # the same heads as numpy, no pickle at inference
python scripts/make_metrics.py         # merges everything into artifacts/metrics.json
python scripts/benchmark_inference.py  # per-clip latency and peak RAM
python scripts/build_app_assets.py     # sample clips, UMAP array, dataset summary
python scripts/make_readme.py          # regenerates this file from metrics.json
```

## Appendix: the from-scratch CNN baseline

| model | family | accuracy | macro F1 | training time (s) | artifact (MB) |
|---|---|---|---|---|---|
| Small CNN (log-mel) | deep | 37.4% +/- 6.6 | 0.347 | 1102 | 0.11 |

A three-block CNN (about 27k parameters) trained from scratch on the log-mel images for 40
epochs, scored on the same five folds. It is kept in the repository as the honest
from-scratch baseline and it is deliberately not surfaced in the app: on 50 classes with
1600 training clips it is far behind the pretrained encoders, and the app is about the
comparison that matters. Its training script, cross-validation output and model file are
all here so the number stays reproducible.

## Caveats

- **The AST and PANNs numbers are transfer learning, not a clean measure of generalisation.** Both encoders were pretrained on AudioSet, which contains most of the ESC-50 sound classes, and AudioSet is built from YouTube audio while ESC-50 clips come from Freesound. Overlap with the pretraining data was not checked, so treat those two scores as upper bounds.
- **The from-scratch CNN is deliberately small (about 25k parameters) and trained for 40 epochs on one CPU core.** That is the honest reason its accuracy is low: the point of the comparison is what pretraining buys you, not how far a tiny CNN can be pushed with a bigger budget.
- **Every number here was measured on this machine.** Nothing is copied from a paper or estimated.
