"""One command for everything: ingest -> validate/clean -> train/select/evaluate
(+ MLflow) -> drift report -> figures.

Run:  python -m src.pipeline
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time

from src.config import load_config
from src.data.clean import process_all
from src.data.ingest import ingest
from src.models.train import run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force-download", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("alembic", "mlflow"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(a.config)
    t0 = time.perf_counter()
    logging.info("STEP 1/5  ingest")
    ingest(cfg, force=a.force_download)
    logging.info("STEP 2/5  validate & clean")
    print(process_all(cfg).T.to_string())
    logging.info("STEP 3/5  train, select, evaluate (about 4 minutes)")
    out = run(cfg)
    logging.info("STEP 4/5  drift report + latency")
    subprocess.run([sys.executable, "-m", "src.monitoring.drift"], check=True)
    subprocess.run([sys.executable, "-m", "src.evaluation.latency"], check=True)
    logging.info("STEP 5/5  figures")
    subprocess.run([sys.executable, "-m", "src.visualization.plots"], check=True)

    print(f"\n=== Released model: {out['chosen']} ===")
    print(out["test"][["model", "pr_auc", "pr_auc_ci", "roc_auc", "precision_at_cap",
                       "lift_at_cap", "extra_false_per_week"]].round(3).to_string(index=False))
    logging.info("pipeline finished in %.0fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
