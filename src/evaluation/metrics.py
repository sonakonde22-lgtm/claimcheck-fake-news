"""Metrics that match the business decision.

The desk can verify only a fixed share of incoming claims (capacity, 20%).
The model's job is to RANK claims so the checked share contains as many
false claims as possible. So the headline metrics are:

* precision@capacity - share of checked claims that turn out false,
* recall@capacity    - share of all false claims that get checked,
* lift               - precision@capacity / base rate (how much better than random),
* PR-AUC (average precision) and ROC-AUC as threshold-free ranking quality,
* plus accuracy and macro-F1 at 0.5 for comparison with the literature.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)


def top_k_mask(scores: np.ndarray, share: float) -> np.ndarray:
    """Boolean mask of the highest-scoring `share` of items (ties broken by order)."""
    k = max(1, int(round(share * len(scores))))
    idx = np.argsort(-scores, kind="stable")[:k]
    mask = np.zeros(len(scores), dtype=bool)
    mask[idx] = True
    return mask


def triage_metrics(y: np.ndarray, p: np.ndarray, capacity: float) -> dict:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    sel = top_k_mask(p, capacity)
    base = y.mean()
    prec = y[sel].mean()
    return {
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, p),
        "precision_at_cap": prec,
        "recall_at_cap": y[sel].sum() / max(y.sum(), 1),
        "lift_at_cap": prec / base if base else np.nan,
        "accuracy": accuracy_score(y, p >= 0.5),
        "macro_f1": f1_score(y, p >= 0.5, average="macro"),
        "base_rate": base,
    }


def bootstrap_ci(y, p, capacity: float, n: int = 1000, seed: int = 42,
                 keys=("pr_auc", "roc_auc", "precision_at_cap")) -> dict:
    """95% percentile bootstrap intervals for the test-set metrics."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = triage_metrics(y[i], p[i], capacity)
        for k in keys:
            vals[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in vals.items()}


def business_value(precision_at_cap: float, base_rate: float, cfg: dict) -> dict:
    """Weekly effect for the desk: false claims caught and researcher time saved."""
    b = cfg["business"]
    checks = b["claims_per_week"] * b["capacity_share"]
    found_model = checks * precision_at_cap
    found_random = checks * base_rate
    # checks a random process would need to find as many false claims as the model
    checks_needed_random = found_model / base_rate
    hours_saved = (checks_needed_random - checks) * b["hours_per_check"]
    return {"checks_per_week": checks, "false_found_model": found_model,
            "false_found_random": found_random, "extra_false_per_week": found_model - found_random,
            "hours_saved_per_week": hours_saved,
            "eur_saved_per_year": hours_saved * b["hourly_cost_eur"] * 48}
