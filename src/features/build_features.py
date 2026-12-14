"""Feature definitions as scikit-learn transformers.

Everything is fitted INSIDE a Pipeline, so vocabularies, category lists and
scalers are learned from the training split only and re-applied unchanged to
validation, test and live claims (no preprocessing leakage).

Inputs available at triage time (before any fact-check exists):
* statement text, subject tags, venue/context, speaker job and state,
* the speaker's track record: verdicts of the speaker's claims in the TRAINING
  data (out-of-fold for training rows, see src/data/clean.py).
NOT available at triage time and therefore never used by deployable models:
* the journalist's justification (written during the fact-check),
* the dataset's credit-history counts, which contain the claim's own verdict
  (raw) or reveal it by which count was decremented ("corrected").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# order: three "false-ish" verdicts first, then three "true-ish"
HISTORY = ["h_pants_fire", "h_false", "h_barely_true", "h_half_true", "h_mostly_true", "h_true"]
_TRAIN = ["hist_pants_fire", "hist_false", "hist_barely_true", "hist_half_true",
          "hist_mostly_true", "hist_true"]
# dataset columns (no "true" count exists in LIAR) - used only by leakage demos
_DATASET = ["pants_fire_c", "false_c", "barely_true_c", "half_true_c", "mostly_true_c", None]
CATEGORICAL = ["context", "job", "state"]


def model_frame(df: pd.DataFrame, history: str = "train_labels",
                with_justification: bool = False) -> pd.DataFrame:
    """Columns the models consume.

    history = 'train_labels' (leakage-free, deployable) | 'raw' | 'corrected' (leaky demos)
    """
    X = df[["statement", "subjects", "context", "job", "state", "party"]].copy()
    for h, tr, ds in zip(HISTORY, _TRAIN, _DATASET):
        if history == "train_labels":
            X[h] = df[tr].astype(float).to_numpy()
        else:
            col = None if ds is None else (ds if history == "raw" else f"{ds}_prior")
            X[h] = 0.0 if col is None else df[col].astype(float).to_numpy()
    if with_justification:
        X["statement"] = df["statement"] + " " + df["justification"]
    return X


def split_subjects(text: str) -> list[str]:
    """'health-care,taxes' -> ['health-care', 'taxes'] (module-level: picklable)."""
    return [t.strip() for t in str(text).split(",") if t.strip()]


def history_features(X) -> np.ndarray:
    """log counts + total + smoothed share of false-ish verdicts in the track record."""
    a = np.asarray(X, dtype=float)
    total = a.sum(axis=1, keepdims=True)
    false_ish = a[:, :3].sum(axis=1, keepdims=True)          # pants-fire, false, barely-true
    rate = (false_ish + 1.0) / (total + 2.0)                 # Laplace smoothing
    return np.hstack([np.log1p(a), np.log1p(total), rate, (total == 0).astype(float)])


def history_names(_, __=None) -> np.ndarray:
    return np.array([f"log_{h}" for h in HISTORY] + ["log_total_history", "false_rate_history",
                                                     "no_history"])


def text_union(cfg: dict) -> FeatureUnion:
    w, c = cfg["features"]["tfidf_word"], cfg["features"]["tfidf_char"]
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=tuple(w["ngram_range"]), min_df=w["min_df"],
                                 max_features=w["max_features"], sublinear_tf=w["sublinear_tf"],
                                 strip_accents="unicode", lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(c["ngram_range"]),
                                 min_df=c["min_df"], max_features=c["max_features"],
                                 sublinear_tf=c["sublinear_tf"], lowercase=True)),
    ])


def _meta_transformers(cfg: dict, dense: bool) -> list:
    f = cfg["features"]
    cats = [("context", f["top_contexts"]), ("job", f["top_jobs"]), ("state", f["top_states"])]
    tr = [(f"cat_{c}", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=n,
                                     sparse_output=not dense), [c]) for c, n in cats]
    if f.get("use_party"):
        tr.append(("cat_party", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=8,
                                              sparse_output=not dense), ["party"]))
    tr.append(("subjects", CountVectorizer(tokenizer=split_subjects, token_pattern=None,
                                           lowercase=False, binary=True, min_df=5), "subjects"))
    tr.append(("history", Pipeline([
        ("eng", FunctionTransformer(history_features, feature_names_out=history_names)),
        ("scale", StandardScaler())]), HISTORY))
    return tr


def text_only_features(cfg: dict) -> ColumnTransformer:
    return ColumnTransformer([("text", text_union(cfg), "statement")])


def full_sparse_features(cfg: dict) -> ColumnTransformer:
    """Text + metadata + history, sparse: for linear models."""
    return ColumnTransformer([("text", text_union(cfg), "statement"), *_meta_transformers(cfg, False)])


def full_dense_features(cfg: dict) -> ColumnTransformer:
    """Text compressed with SVD + metadata + history, dense: for gradient boosting."""
    text = Pipeline([("tfidf", text_union(cfg)),
                     ("svd", TruncatedSVD(cfg["models"]["svd_components"],
                                          random_state=cfg["project"]["random_seed"]))])
    return ColumnTransformer([("text", text, "statement"), *_meta_transformers(cfg, True)],
                             sparse_threshold=0.0)
