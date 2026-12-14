"""Load the released model and score new claims, with an explanation.

Used by the Streamlit app, the REST API and the batch CLI, so all three give
identical answers.

CLI:  python -m src.models.predict --statement "..." [--speaker ...] [--subjects ...]
      python -m src.models.predict --csv claims.csv --out ranked.csv
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.data.clean import normalise_context
from src.features.build_features import HISTORY

HIST_SRC = ["hist_pants_fire", "hist_false", "hist_barely_true", "hist_half_true",
            "hist_mostly_true", "hist_true"]


@dataclass
class Released:
    pipe: object
    card: dict
    history: pd.DataFrame


@lru_cache(maxsize=1)
def load_released() -> Released:
    cfg = load_config()
    pipe = joblib.load(project_path("models/claimcheck_model.joblib"))
    with open(project_path("models/model_card.json"), encoding="utf-8") as fh:
        card = json.load(fh)
    hist = pd.read_parquet(project_path(cfg["data"]["processed_dir"]) / "speaker_history.parquet")
    return Released(pipe, card, hist.set_index("speaker"))


def _norm(v) -> str:
    v = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    v = " ".join(v.strip().lower().split())
    return v or "unknown"


def to_frame(claims: pd.DataFrame, rel: Released) -> pd.DataFrame:
    """Raw claim records -> model input frame (speaker track record looked up)."""
    c = claims.copy()
    for col in ["subjects", "speaker", "job", "state", "party", "context"]:
        c[col] = c[col].map(_norm) if col in c else "unknown"
    c["context"] = normalise_context(c["context"])
    c["subjects"] = c["subjects"].str.replace(r"\s*,\s*", ",", regex=True).str.replace(" ", "-")
    hist = rel.history.reindex(c["speaker"]).fillna(0)
    X = c[["statement", "subjects", "context", "job", "state", "party"]].copy()
    for h, src in zip(HISTORY, HIST_SRC):
        X[h] = hist[src].to_numpy(dtype=float)
    return X


def band(p: float, card: dict) -> str:
    if p >= card["threshold_high"]:
        return "HIGH - check first"
    if p >= card["threshold_low"]:
        return "MEDIUM - check if capacity allows"
    return "LOW - unlikely to be false"


def explain(rel: Released, X_row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Per-feature contribution (coefficient x value) for linear models."""
    model = rel.pipe.named_steps["m"]
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "contribution"])
    feats = rel.pipe.named_steps["f"]
    x = feats.transform(X_row)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contrib = x * model.coef_[0]
    names = feats.get_feature_names_out()
    # History features are standardised, so each count's contribution is relative to an
    # average speaker; users only need the combined effect of the track record.
    hist = np.char.startswith(names.astype(str), "history__")
    h = X_row[HISTORY].to_numpy(dtype=float)[0]
    total = h.sum()
    label = ("speaker track record: none (new speaker)" if total == 0 else
             f"speaker track record: {int(total)} checks, {h[:3].sum() / total:.0%} false-ish")
    nz = np.flatnonzero((contrib != 0) & ~hist)
    df = pd.DataFrame({"feature": list(names[nz]) + [label],
                       "contribution": list(contrib[nz]) + [contrib[hist].sum()]})
    df["feature"] = (df["feature"].str.replace("text__word__", "word: ", regex=False)
                     .str.replace("text__char__", "chars: ", regex=False)
                     .str.replace("subjects__", "subject: ", regex=False)
                     .str.replace(r"cat_(\w+)__\w+?_", r"\1: ", regex=True)
                     .str.replace("infrequent_sklearn", "other / rare value", regex=False))
    df = df[~df["feature"].str.startswith("chars: ")]  # char n-grams are unreadable for users
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(top)


def score(claims: pd.DataFrame) -> pd.DataFrame:
    rel = load_released()
    X = to_frame(claims, rel)
    p = rel.pipe.predict_proba(X)[:, 1]
    out = claims.copy()
    out["p_likely_false"] = p
    out["priority"] = [band(v, rel.card) for v in p]
    out["speaker_known"] = (X[HISTORY].sum(axis=1) > 0).to_numpy()
    return out


def score_one(statement: str, **meta) -> dict:
    rel = load_released()
    claim = pd.DataFrame([{"statement": statement, **meta}])
    res = score(claim).iloc[0]
    ex = explain(rel, to_frame(claim, rel))
    return {"p_likely_false": float(res.p_likely_false), "priority": res.priority,
            "speaker_known": bool(res.speaker_known), "model": rel.card["model"],
            "explanation": [{"feature": f, "contribution": round(float(c), 4)}
                            for f, c in zip(ex.feature, ex.contribution)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--statement")
    ap.add_argument("--speaker", default="")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--context", default="")
    ap.add_argument("--csv", help="CSV with at least a 'statement' column")
    ap.add_argument("--out", default="ranked_claims.csv")
    a = ap.parse_args()
    if a.csv:
        ranked = score(pd.read_csv(a.csv)).sort_values("p_likely_false", ascending=False)
        ranked.to_csv(a.out, index=False)
        print(ranked[["statement", "p_likely_false", "priority"]].head(15).to_string(index=False))
        print(f"\n{len(ranked)} claims ranked -> {a.out}")
    else:
        print(json.dumps(score_one(a.statement, speaker=a.speaker, subjects=a.subjects,
                                   context=a.context), indent=2))


if __name__ == "__main__":
    main()
