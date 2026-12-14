"""Post-deployment monitoring: is the incoming stream of claims still like the training data?

Label-free checks (verdicts arrive weeks later, so we cannot wait for them):
* PSI of the model's predicted probabilities vs the validation reference,
* out-of-vocabulary (OOV) rate: share of words never seen in training,
* share of claims from speakers with no track record.

A PSI > 0.25 or an OOV rate above the configured limit triggers a retraining review.

Run:  python -m src.monitoring.drift                 # demo on built-in batches
      python -m src.monitoring.drift --csv new.csv   # your own batch
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.data.clean import load_split
from src.models.predict import load_released, score

TOKEN = re.compile(r"(?u)\b\w\w+\b")


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def oov_rate(texts: pd.Series, vocab: set) -> float:
    toks = [t for s in texts.str.lower() for t in TOKEN.findall(s)]
    return float(np.mean([t not in vocab for t in toks])) if toks else 0.0


def check(batch: pd.DataFrame, reference_p: np.ndarray, vocab: set, cfg: dict, name: str) -> dict:
    s = score(batch)
    out = {"batch": name, "claims": len(batch),
           "psi_scores": psi(reference_p, s["p_likely_false"].to_numpy()),
           "oov_rate": oov_rate(batch["statement"], vocab),
           "unknown_speaker_share": float((~s["speaker_known"]).mean()),
           "mean_p_likely_false": float(s["p_likely_false"].mean())}
    m = cfg["monitoring"]
    out["alert"] = bool(out["psi_scores"] > m["psi_alert"] or out["oov_rate"] > m["oov_alert"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv")
    a = ap.parse_args()
    cfg = load_config()
    rel = load_released()
    vocab = set(rel.pipe.named_steps["f"].named_transformers_["text"]
                .transformer_list[0][1].vocabulary_)
    vocab = {w for v in vocab for w in v.split()}
    val, test = load_split(cfg, "val"), load_split(cfg, "test")
    ref = score(val)["p_likely_false"].to_numpy()
    cols = ["statement", "subjects", "speaker", "job", "state", "party", "context"]
    if a.csv:
        batches = [("your batch", pd.read_csv(a.csv))]
    else:
        unseen = test[(test.filter(like="hist_").sum(axis=1) == 0)]
        batches = [("test split (normal week)", test[cols]),
                   ("new speakers only (shift)", unseen[cols]),
                   ("one topic: health-care", test[test.subjects.str.contains("health-care")][cols]),
                   ("synthetic off-domain (tech news)", pd.DataFrame({"statement": [
                       "The new smartphone chip uses a 2 nanometre process and doubles battery life.",
                       "Cloud outage took down streaming platforms for six hours on Tuesday.",
                       "Generative AI startups raised record venture funding this quarter.",
                       "Quantum processors reached one thousand qubits in a lab demonstration.",
                       "The open-source framework added GPU kernels for transformer inference."] * 20}))]
    rows = [check(b, ref, vocab, cfg, n) for n, b in batches]
    rep = pd.DataFrame(rows)
    out = project_path("reports/results/drift_report.csv")
    rep.to_csv(out, index=False)
    print(rep.round(3).to_string(index=False))
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
