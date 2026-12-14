import numpy as np
import pandas as pd

from src.evaluation.metrics import business_value, top_k_mask, triage_metrics
from src.features.build_features import HISTORY, history_features, model_frame, text_only_features


def _df(n=4):
    d = pd.DataFrame({"statement": ["alpha beta", "gamma delta", "alpha gamma", "beta delta"][:n],
                      "justification": ["SECRET RULING"] * n, "subjects": ["taxes"] * n,
                      "context": ["ad"] * n, "job": ["x"] * n, "state": ["y"] * n, "party": ["z"] * n})
    for c in ["hist_pants_fire", "hist_false", "hist_barely_true", "hist_half_true",
              "hist_mostly_true", "hist_true"]:
        d[c] = 1
    return d


def test_deployable_frame_has_no_justification():
    X = model_frame(_df())
    assert not X["statement"].str.contains("SECRET").any()
    assert list(X.columns[-6:]) == HISTORY


def test_vocabulary_learned_from_training_only(cfg):
    f = text_only_features(cfg).fit(model_frame(_df()))
    vocab = f.named_transformers_["text"].transformer_list[0][1].vocabulary_
    assert "unseenword" not in vocab


def test_history_rate_is_smoothed():
    out = history_features(np.zeros((1, 6)))
    assert out[0, -2] == 0.5 and out[0, -1] == 1.0   # no history -> neutral rate, flag set


def test_top_k_precision_and_lift():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert top_k_mask(p, 0.2).sum() == 2
    m = triage_metrics(y, p, 0.2)
    assert m["precision_at_cap"] == 1.0 and m["recall_at_cap"] == 1.0
    assert abs(m["lift_at_cap"] - 5.0) < 1e-9


def test_business_value(cfg):
    v = business_value(0.6, 0.4, cfg)
    assert v["checks_per_week"] == 50
    assert abs(v["extra_false_per_week"] - 10) < 1e-9
    assert abs(v["hours_saved_per_week"] - (75 - 50) * 3) < 1e-9
