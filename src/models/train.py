"""Train, compare and select models; evaluate the winner ONCE on the test split.

Experiments (all fitted on train, compared on validation):

| name                    | role                          | deployable |
|-------------------------|-------------------------------|------------|
| naive_prior             | naive baseline (random rank)  | yes        |
| text_logreg             | simple baseline: TF-IDF + LR  | yes        |
| full_logreg             | challenger: text+meta+history | yes        |
| full_hgb                | challenger: gradient boosting | yes        |
| leak_raw_history        | leakage demo (own verdict in history) | NO |
| leak_corrected_history  | leakage demo (own verdict subtracted) | NO |
| leak_justification      | leakage demo (journalist's ruling text) | NO |
| fair_with_party         | fairness ablation (+ party)   | policy: NO |

Run:  python -m src.models.train
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import load_config, project_path
from src.data.clean import load_split
from src.evaluation.metrics import bootstrap_ci, business_value, top_k_mask, triage_metrics
from src.features.build_features import (full_dense_features, full_sparse_features,
                                         model_frame, text_only_features)

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
log = logging.getLogger(__name__)


def _lr(C: float, seed: int, multi: bool = False) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=3000, solver="saga" if multi else "liblinear",
                              random_state=seed)


def experiments(cfg: dict) -> dict:
    """name -> (pipeline factory(C), frame kwargs, tune_C, deployable, description)."""
    seed = cfg["project"]["random_seed"]
    party_cfg = {**cfg, "features": {**cfg["features"], "use_party": True}}
    h = cfg["models"]["hgb"]
    return {
        "naive_prior": (lambda C: Pipeline([("f", text_only_features(cfg)),
                                            ("m", DummyClassifier(strategy="prior"))]),
                        {}, False, True, "Predicts the base rate: random ranking"),
        "text_logreg": (lambda C: Pipeline([("f", text_only_features(cfg)), ("m", _lr(C, seed))]),
                        {}, True, True, "TF-IDF words+chars, logistic regression"),
        "full_logreg": (lambda C: Pipeline([("f", full_sparse_features(cfg)), ("m", _lr(C, seed))]),
                        {}, True, True, "Text + subject/venue/job/state + speaker history, LR"),
        "full_hgb": (lambda C: Pipeline([("f", full_dense_features(cfg)),
                                         ("m", HistGradientBoostingClassifier(
                                             max_iter=h["max_iter"], learning_rate=h["learning_rate"],
                                             max_depth=h["max_depth"], l2_regularization=h["l2_regularization"],
                                             random_state=seed))]),
                     {}, False, True, "SVD text + metadata + history, gradient boosting"),
        "leak_raw_history": (lambda C: Pipeline([("f", full_sparse_features(cfg)), ("m", _lr(C, seed))]),
                             {"history": "raw"}, True, False, "LEAKY: history counts include own verdict"),
        "leak_corrected_history": (lambda C: Pipeline([("f", full_dense_features(cfg)),
                                                       ("m", HistGradientBoostingClassifier(
                                                           max_iter=h["max_iter"], learning_rate=h["learning_rate"],
                                                           max_depth=h["max_depth"], l2_regularization=h["l2_regularization"],
                                                           random_state=seed))]),
                                   {"history": "corrected"}, False, False,
                                   "LEAKY: dataset counts minus own verdict (gradient boosting)"),
        "leak_justification": (lambda C: Pipeline([("f", full_sparse_features(cfg)), ("m", _lr(C, seed))]),
                               {"with_justification": True}, True, False,
                               "LEAKY: adds the journalist's ruling text"),
        "fair_with_party": (lambda C: Pipeline([("f", full_sparse_features(party_cfg)), ("m", _lr(C, seed))]),
                            {}, True, False, "Ablation: adds party affiliation"),
    }


def fit_and_validate(cfg, name, spec, train, val):
    factory, fkw, tune, _, _ = spec
    Xtr, Xva = model_frame(train, **fkw), model_frame(val, **fkw)
    cap = cfg["business"]["capacity_share"]
    best = None
    for C in (cfg["models"]["logreg_C_grid"] if tune else [1.0]):
        t0 = time.perf_counter()
        pipe = factory(C).fit(Xtr, train["y"])
        fit_s = time.perf_counter() - t0
        p = pipe.predict_proba(Xva)[:, 1]
        m = triage_metrics(val["y"], p, cap)
        log.info("%-20s C=%-5s val PR-AUC=%.3f P@cap=%.3f", name, C, m["pr_auc"], m["precision_at_cap"])
        if best is None or m["pr_auc"] > best["metrics"]["pr_auc"]:
            best = {"C": C, "pipe": pipe, "metrics": m, "fit_seconds": fit_s, "val_scores": p}
    # Week 7: training score next to validation score -> overfitting gap
    best["train_metrics"] = triage_metrics(train["y"], best["pipe"].predict_proba(Xtr)[:, 1], cap)
    return best


def cross_validate(cfg, spec, C, train) -> tuple[float, float]:
    """5-fold stratified CV on train: stability of PR-AUC (mean, std)."""
    factory, fkw, *_ = spec
    X, y = model_frame(train, **fkw), train["y"].to_numpy()
    skf = StratifiedKFold(cfg["evaluation"]["cv_folds"], shuffle=True,
                          random_state=cfg["project"]["random_seed"])
    vals = []
    for tr, te in skf.split(X, y):
        p = factory(C).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        vals.append(triage_metrics(y[te], p, cfg["business"]["capacity_share"])["pr_auc"])
    return float(np.mean(vals)), float(np.std(vals))


def select(results: dict, cfg: dict) -> str:
    """Highest val PR-AUC among deployable models; simpler model wins near-ties."""
    order = ["text_logreg", "full_logreg", "full_hgb"]  # increasing complexity
    best = order[0]
    for name in order[1:]:
        if results[name]["metrics"]["pr_auc"] >= results[best]["metrics"]["pr_auc"] + cfg["models"]["min_gain"]:
            best = name
    return best


def six_class_accuracy(cfg, train, val, test) -> dict:
    """Same feature set, 6-way PolitiFact label: comparison with Wang (2017)."""
    seed = cfg["project"]["random_seed"]
    out = {}
    for name, feats in [("text_logreg", text_only_features), ("full_logreg", full_sparse_features)]:
        pipe = Pipeline([("f", feats(cfg)), ("m", LogisticRegression(C=1.0, max_iter=3000, random_state=seed))])
        pipe.fit(model_frame(train), train["label6"])
        out[name] = {s: float((pipe.predict(model_frame(d)) == d["label6"]).mean())
                     for s, d in [("val", val), ("test", test)]}
    return out


def fairness_table(test: pd.DataFrame, p: np.ndarray, cap: float) -> pd.DataFrame:
    """Error rates by party at the capacity cut-off (party is NOT a model input)."""
    sel = top_k_mask(p, cap)
    grp = test["party"].where(test["party"].isin(["republican", "democrat"]), "other / none")
    rows = []
    for g in ["republican", "democrat", "other / none"]:
        m = (grp == g).to_numpy()
        y, s = test["y"].to_numpy()[m], sel[m]
        rows.append({"group": g, "claims": int(m.sum()), "share_likely_false": y.mean(),
                     "share_flagged": s.mean(),
                     "precision_flagged": y[s].mean() if s.any() else np.nan,
                     "recall_false": s[y == 1].mean() if (y == 1).any() else np.nan,
                     "false_positive_rate": s[y == 0].mean() if (y == 0).any() else np.nan})
    return pd.DataFrame(rows)


def subject_table(test: pd.DataFrame, p: np.ndarray, cap: float, top: int = 12) -> pd.DataFrame:
    """Which topics carry the most false claims, and how well the model covers them."""
    sel = top_k_mask(p, cap)
    t = test.assign(sel=sel, subject=test["subjects"].str.split(",")).explode("subject")
    g = t.groupby("subject").agg(claims=("y", "size"), share_false=("y", "mean"),
                                 flagged=("sel", "mean"))
    g["recall_false"] = t[t.y == 1].groupby("subject")["sel"].mean()
    return g.sort_values("claims", ascending=False).head(top).reset_index()


def log_mlflow(cfg, results, specs, cv, chosen, test_m):
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        log.warning("mlflow not installed - skipping tracking")
        return
    uri = cfg["tracking"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + str(project_path(uri.removeprefix("sqlite:///")))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["tracking"]["experiment_name"])
    for name, r in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"deployable": specs[name][3], "description": specs[name][4],
                             "selected": name == chosen})
            mlflow.log_params({"C": r["C"], **specs[name][1]})
            mlflow.log_metrics({f"val_{k}": float(v) for k, v in r["metrics"].items()})
            mlflow.log_metric("fit_seconds", r["fit_seconds"])
            if name in cv:
                mlflow.log_metrics({"cv_pr_auc_mean": cv[name][0], "cv_pr_auc_std": cv[name][1]})
            if name == chosen:
                mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_m.items()})
                mlflow.log_artifact(str(project_path("models/model_card.json")))


def run(cfg: dict) -> dict:
    res, mdl = project_path("reports/results"), project_path("models")
    res.mkdir(parents=True, exist_ok=True)
    mdl.mkdir(parents=True, exist_ok=True)
    train, val, test = (load_split(cfg, s) for s in ("train", "val", "test"))
    specs = experiments(cfg)
    cap = cfg["business"]["capacity_share"]

    results = {n: fit_and_validate(cfg, n, s, train, val) for n, s in specs.items()}
    chosen = select(results, cfg)
    log.info("selected model: %s", chosen)

    cv = {n: cross_validate(cfg, specs[n], results[n]["C"], train)
          for n in ("text_logreg", "full_logreg", "full_hgb")}

    # ---- the ONE look at the test split: chosen model + baselines for context
    test_rows, test_scores = [], {}
    for n in ("naive_prior", "text_logreg", "full_logreg", "full_hgb", chosen):
        if n in test_scores:
            continue
        p = results[n]["pipe"].predict_proba(model_frame(test, **specs[n][1]))[:, 1]
        test_scores[n] = p
        m = triage_metrics(test["y"], p, cap)
        ci = bootstrap_ci(test["y"], p, cap, cfg["evaluation"]["bootstrap_samples"], cfg["project"]["random_seed"])
        test_rows.append({"model": n, **m, **{f"{k}_ci": f"{lo:.3f}-{hi:.3f}" for k, (lo, hi) in ci.items()},
                          **business_value(m["precision_at_cap"], m["base_rate"], cfg)})
    test_df = pd.DataFrame(test_rows)

    val_df = pd.DataFrame([{"model": n, "deployable": specs[n][3], "description": specs[n][4],
                            "C": r["C"], "fit_seconds": r["fit_seconds"], **r["metrics"],
                            "train_pr_auc": r["train_metrics"]["pr_auc"],
                            "train_roc_auc": r["train_metrics"]["roc_auc"],
                            "cv_pr_auc_mean": cv.get(n, (np.nan,))[0],
                            "cv_pr_auc_std": cv.get(n, (np.nan, np.nan))[1]}
                           for n, r in results.items()])
    # fairness for chosen model, and for the variant that uses party
    p_party = results["fair_with_party"]["pipe"].predict_proba(model_frame(test))[:, 1]
    fair = pd.concat([fairness_table(test, test_scores[chosen], cap).assign(model=chosen),
                      fairness_table(test, p_party, cap).assign(model="fair_with_party")])
    subj = subject_table(test, test_scores[chosen], cap)
    six = six_class_accuracy(cfg, train, val, test)

    val_df.to_csv(res / "validation_results.csv", index=False)
    test_df.to_csv(res / "test_results.csv", index=False)
    fair.to_csv(res / "fairness_by_party.csv", index=False)
    subj.to_csv(res / "subjects_test.csv", index=False)
    with open(res / "six_class_accuracy.json", "w") as fh:
        json.dump(six, fh, indent=2)
    pd.DataFrame({"id": test["id"], "y": test["y"], **{f"p_{k}": v for k, v in test_scores.items()}}) \
        .to_csv(res / "test_scores.csv", index=False)

    # ---- persist the deployable model + its operating thresholds
    pipe = results[chosen]["pipe"]
    val_p = results[chosen]["val_scores"]
    high = float(np.quantile(val_p, 1 - cap))      # top 20% on validation -> "check first"
    low = float(np.quantile(val_p, 0.5))           # below median -> "low priority"
    joblib.dump(pipe, mdl / "claimcheck_model.joblib")
    card = {"model": chosen, "description": specs[chosen][4], "C": results[chosen]["C"],
            "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_rows": len(train), "threshold_high": high, "threshold_low": low,
            "capacity_share": cap,
            "validation": {k: float(v) for k, v in results[chosen]["metrics"].items()},
            "test": {k: float(v) for k, v in triage_metrics(test["y"], test_scores[chosen], cap).items()}}
    with open(mdl / "model_card.json", "w") as fh:
        json.dump(card, fh, indent=2)
    log_mlflow(cfg, results, specs, cv, chosen, card["test"])
    return {"val": val_df, "test": test_df, "fair": fair, "subjects": subj, "six": six,
            "chosen": chosen, "card": card}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run(load_config(a.config))
    pd.set_option("display.width", 220)
    cols = ["model", "deployable", "C", "pr_auc", "roc_auc", "precision_at_cap", "lift_at_cap",
            "accuracy", "cv_pr_auc_mean", "cv_pr_auc_std"]
    print("\nVALIDATION\n" + out["val"][cols].round(3).to_string(index=False))
    print("\nTEST (chosen = %s)\n" % out["chosen"] + out["test"][
        ["model", "pr_auc", "pr_auc_ci", "roc_auc", "precision_at_cap", "precision_at_cap_ci",
         "lift_at_cap", "hours_saved_per_week"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
