"""Week 7: how long does one prediction / one weekly batch take, and what does it cost to run?

Run:  python -m src.evaluation.latency
"""
from __future__ import annotations

import json
import time

import numpy as np

from src.config import load_config, project_path
from src.data.clean import load_split
from src.models.predict import load_released, score, score_one


def main() -> None:
    cfg = load_config()
    t0 = time.perf_counter()
    load_released()
    load_s = time.perf_counter() - t0
    test = load_split(cfg, "test")
    single = []
    for st in test["statement"].head(50):
        t = time.perf_counter()
        score_one(st)
        single.append(1000 * (time.perf_counter() - t))
    batch = test.sample(cfg["business"]["claims_per_week"], random_state=1)
    t = time.perf_counter()
    score(batch)
    batch_s = time.perf_counter() - t
    out = {"model_load_seconds": round(load_s, 2),
           "single_claim_ms_median": round(float(np.median(single)), 1),
           "single_claim_ms_p95": round(float(np.percentile(single, 95)), 1),
           "weekly_batch_claims": len(batch), "weekly_batch_seconds": round(batch_s, 2),
           "retrain_minutes_full_pipeline": "about 4-5 (laptop, 2 cores)"}
    with open(project_path("reports/results/latency.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
