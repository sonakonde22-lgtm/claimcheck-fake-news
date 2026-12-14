"""Validate, clean and standardise the LIAR-PLUS splits -> data/processed/*.parquet.

Hard checks (pipeline stops, "fail loudly"): wrong column count, a split smaller
than 500 rows, more than 1% invalid labels.
Soft issues are logged and fixed by explicit rules:

1. Rows with an unknown label or empty statement are dropped (2 in train).
2. Duplicate statement IDs inside a split: keep the first.
3. A statement that also appears in an EARLIER split is removed from the later
   split (train < val < test) so the test set never contains a training claim.
4. Text fields are trimmed and lower-cased where they are categories.
5. The dataset's credit-history counts INCLUDE the claim's own verdict (dataset
   README) - target leakage. Simply subtracting the own verdict is NOT enough:
   for a speaker seen in training, *which* count went down reveals the label
   (demonstrated by the `leak_corrected_history` experiment). Deployable models
   therefore use a speaker track record rebuilt from TRAINING labels only:
   out-of-fold counts for training rows, full-training counts for val/test/live.

Run:  python -m src.data.clean
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re

import numpy as np
import pandas as pd

from src.config import load_config, project_path

log = logging.getLogger(__name__)

COLUMNS = ["row", "id", "label", "statement", "subjects", "speaker", "job", "state", "party",
           "barely_true_c", "false_c", "half_true_c", "mostly_true_c", "pants_fire_c",
           "context", "justification"]
COUNT_COLS = {"barely-true": "barely_true_c", "false": "false_c", "half-true": "half_true_c",
              "mostly-true": "mostly_true_c", "pants-fire": "pants_fire_c"}
MIN_ROWS = 500


class DataValidationError(ValueError):
    """Raised when a raw file breaks a hard rule."""


def read_raw(path) -> pd.DataFrame:
    # Default CSV quoting matters: QUOTE_NONE splits quoted statements and creates
    # ~60 phantom rows (found during the data audit).
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False)
    if df.shape[1] != len(COLUMNS):
        raise DataValidationError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df


def validate(df: pd.DataFrame, split: str, labels: list[str]) -> dict:
    if len(df) < MIN_ROWS:
        raise DataValidationError(f"{split}: only {len(df)} rows")
    bad_label = ~df["label"].isin(labels)
    if bad_label.mean() > 0.01:
        raise DataValidationError(f"{split}: {bad_label.mean():.1%} unknown labels")
    return {"split": split, "rows_raw": len(df), "invalid_label": int(bad_label.sum()),
            "empty_statement": int((df["statement"].str.strip() == "").sum()),
            "duplicate_id": int(df["id"].duplicated().sum()),
            "missing_job": int((df["job"].str.strip() == "").sum()),
            "missing_state": int((df["state"].str.strip() == "").sum()),
            "missing_context": int((df["context"].str.strip() == "").sum()),
            "missing_justification": int((df["justification"].str.strip() == "").sum())}


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def normalise_context(s: pd.Series) -> pd.Series:
    s = _norm(s).str.replace(r"^(a|an|the) ", "", regex=True).str.rstrip(" .;:,")  # "speech." == "speech"
    return s.replace("", "unknown")


def clean_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lab = cfg["labels"]
    out = df[df["label"].isin(lab["order"]) & (df["statement"].str.strip() != "")].copy()
    out = out.drop_duplicates("id").drop(columns="row")
    out["statement"] = out["statement"].str.strip()
    out["justification"] = out["justification"].fillna("").str.strip()
    for c in ["speaker", "job", "state", "party"]:
        out[c] = _norm(out[c]).replace("", "unknown")
    out["context"] = normalise_context(out["context"])
    out["subjects"] = _norm(out["subjects"]).replace("", "unknown")
    for c in COUNT_COLS.values():
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    # Leakage fix: remove the claim's own verdict from the speaker's history.
    for label, col in COUNT_COLS.items():
        own = out["label"] == label
        out[f"{col}_prior"] = out[col] - own.astype(int)
    out[[f"{c}_prior" for c in COUNT_COLS.values()]] = \
        out[[f"{c}_prior" for c in COUNT_COLS.values()]].clip(lower=0)
    out["label6"] = out["label"].map({l: i for i, l in enumerate(lab["order"])})
    out["y"] = out["label"].isin(lab["likely_false"]).astype(int)
    return out.reset_index(drop=True)


HIST_LABELS = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]


def hist_col(label: str) -> str:
    return "hist_" + label.replace("-", "_")


def speaker_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per speaker: number of claims with each verdict."""
    c = pd.crosstab(df["speaker"], df["label"]).reindex(columns=HIST_LABELS, fill_value=0)
    c = c.drop(index="unknown", errors="ignore")  # missing speaker is not a person
    c.columns = [hist_col(l) for l in HIST_LABELS]
    return c


def add_track_record(train: pd.DataFrame, others: list[pd.DataFrame], folds: int,
                     seed: int) -> tuple[pd.DataFrame, list[pd.DataFrame], pd.DataFrame]:
    """Leakage-free speaker history built from training labels only.

    Training rows get out-of-fold counts (the row's own fold is excluded, so its
    own label never contributes); other splits get counts from all of train.
    """
    cols = [hist_col(l) for l in HIST_LABELS]
    train = train.copy()
    fold = np.random.default_rng(seed).integers(0, folds, len(train))
    oof = np.zeros((len(train), len(cols)))
    for k in range(folds):
        counts = speaker_counts(train[fold != k])
        idx = np.flatnonzero(fold == k)
        oof[idx] = counts.reindex(train["speaker"].iloc[idx]).fillna(0).to_numpy()
    train[cols] = oof.astype(int)
    full = speaker_counts(train)
    out = []
    for d in others:
        d = d.copy()
        d[cols] = full.reindex(d["speaker"]).fillna(0).astype(int).to_numpy()
        out.append(d)
    return train, out, full.reset_index()


def _key(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def process_all(cfg: dict) -> pd.DataFrame:
    raw = project_path(cfg["data"]["raw_dir"])
    out_dir = project_path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    reports, seen, frames = [], set(), {}
    for split, fname in cfg["data"]["files"].items():
        df = read_raw(raw / fname)
        rep = validate(df, split, cfg["labels"]["order"])
        clean = clean_split(df, cfg)
        k = _key(clean["statement"])
        overlap = k.isin(seen)
        rep["dropped_overlap_with_earlier_split"] = int(overlap.sum())
        clean = clean[~overlap].reset_index(drop=True)
        seen |= set(k[~overlap])
        rep["rows_clean"] = len(clean)
        rep["share_likely_false"] = round(float(clean["y"].mean()), 3)
        clean.insert(0, "split", split)
        frames[split] = clean
        reports.append(rep)
        log.info("%-5s raw=%d clean=%d", split, rep["rows_raw"], len(clean))
    train, (val, test), hist = add_track_record(frames["train"], [frames["val"], frames["test"]],
                                                folds=5, seed=cfg["project"]["random_seed"])
    for split, d in [("train", train), ("val", val), ("test", test)]:
        d.to_parquet(out_dir / f"{split}.parquet", index=False)
    # Speaker track record for the app/API: all training verdicts.
    hist.to_parquet(out_dir / "speaker_history.parquet", index=False)
    summary = pd.DataFrame(reports)
    res = project_path("reports/results")
    res.mkdir(parents=True, exist_ok=True)
    summary.to_csv(res / "data_validation.csv", index=False)
    return summary


def load_split(cfg: dict, split: str) -> pd.DataFrame:
    return pd.read_parquet(project_path(cfg["data"]["processed_dir"]) / f"{split}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(process_all(load_config(a.config)).T.to_string())


if __name__ == "__main__":
    main()
