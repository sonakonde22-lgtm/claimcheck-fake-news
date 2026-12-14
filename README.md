# ClaimCheck: AI triage of political claims for a fact-checking desk

**M516 Business Project in Big Data & AI** · Topic: *Detecting and Mitigating Fake News*

| | |
|---|---|
| Author | Sona Tumkur Nataraju (Student ID: GH1050773) |
| Repository | https://github.com/sonakonde22-lgtm/claimcheck-fake-news |
| Video demonstration | `<VIDEO LINK – add after uploading the video>` |
| Dataset (direct URL) | https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/train2.tsv |

## Overview

ClaimCheck predicts how likely a political claim is to be rated *false* by professional fact-checkers,
so that a fact-checking desk that can verify only 1 in 5 incoming claims checks the riskiest first.
Researchers still decide every verdict.

**Status:** complete MVP. Pipeline, released model, web app, REST API, tests, monitoring and documentation
are done. Next step: an 8-week pilot with a fact-checking desk (see [`weeks/week07_evaluation`](weeks/week07_evaluation/README.md)).

* **Web app** (Streamlit): check a claim · weekly triage queue · "can you beat the model?" teaching mode · model insights
* **REST API** (FastAPI): `/predict` and `/triage` for a newsroom CMS or chat bot
* **Pipeline**: download → validate → clean → leak-free features → baselines + challengers → one-time test → MLflow → drift monitor

## Result (untouched test set, 1,262 claims)

| Model | PR-AUC (95% CI) | ROC-AUC | False claims in the top 20% |
|---|---|---|---|
| Random queue (naive) | 0.437 | 0.500 | 43.7% (base rate) |
| Text only, logistic regression (baseline) | 0.608 (0.567–0.651) | 0.673 | 64.7% |
| **Text + metadata, logistic regression (released)** | **0.649 (0.607–0.692)** | **0.705** | **69.8%** (63.5–75.0%) |
| Text + metadata, gradient boosting | 0.618 (0.576–0.665) | 0.681 | 65.1% |

For a desk that checks 50 of 250 claims a week, this means about **35 false claims found instead of 22**.
6-class accuracy 27.7% vs 27.4% for the best model in the LIAR paper (Wang, 2017).
The leakage audit, fairness check and limitations are in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`weeks/week07_evaluation`](weeks/week07_evaluation/README.md).

## Screenshots

| Check a claim | Weekly triage queue |
|---|---|
| ![Check a claim](reports/figures/screen_app_check.png) | ![Triage queue](reports/figures/screen_app_queue.png) |

| Main result: share of false claims in the check queue | System architecture |
|---|---|
| ![Capacity curve](reports/figures/fig_capacity_curve.png) | ![Architecture](reports/figures/fig_architecture.png) |

All figures and screenshots: [`reports/figures/`](reports/figures/). Numbers behind them: [`reports/results/`](reports/results/).

## Setup & data

* **Environment:** Python 3.11–3.15; tested on macOS (Apple silicon, Python 3.15) and Ubuntu Linux (Python 3.13);
  runs on a normal laptop CPU, no GPU needed. Exact package versions are pinned in `requirements.txt`.
* **Step-by-step guide for Windows and macOS: [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md).**
* Data: **LIAR-PLUS** (Alhindi, Petridis & Muresan, 2018; extends LIAR, Wang, 2017). 12,779 PolitiFact claims, six verdict labels. Research-use licence.
  Direct URLs (downloaded automatically):
  * https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/train2.tsv
  * https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/val2.tsv
  * https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/test2.tsv

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline                                  # ~5 min: data → model → results → figures
python -m pytest -v                                     # 15 tests
streamlit run app/streamlit_app.py                      # app  → http://localhost:8501
uvicorn api.main:app --port 8000                        # API  → http://localhost:8000/docs
```
Shortcut: `bash run_all.sh` (macOS/Linux) or double-click `run_all.bat` (Windows).
To run everything step by step in Jupyter or VS Code, open `notebooks/00_run_project.ipynb`.

## Run the pipeline, stage by stage

`python -m src.pipeline` runs all stages in order. To run them one at a time:

| # | Command | What it produces |
|---|---|---|
| 1 | `python -m src.data.ingest` | `data/raw/train2.tsv`, `val2.tsv`, `test2.tsv` and `data/raw/manifest.csv` (size + SHA-256 per file) |
| 2 | `python -m src.data.clean` | `data/processed/{train,val,test}.parquet`, `speaker_history.parquet`; prints the data-quality table (also `reports/results/data_validation.csv`) |
| 3 | `python -m src.models.train` | `models/claimcheck_model.joblib` + `model_card.json`; `reports/results/validation_results.csv`, `test_results.csv`, `fairness_by_party.csv`, `subjects_test.csv`; runs in `mlflow.db` |
| 4 | `python -m src.monitoring.drift` | `reports/results/drift_report.csv` |
| 5 | `python -m src.evaluation.latency` | `reports/results/latency.json` |
| 6 | `python -m src.visualization.plots` | figures in `reports/figures/` |

## Experiment log

All runs are tracked with MLflow in `mlflow.db` (SQLite), experiment **`claimcheck-fake-news`**:

```bash
pip install mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://localhost:5000
```

* One run per experiment (8 in total), with parameters (C, history source), validation metrics, 5-fold CV mean/std and fit time.
* Tags: `deployable` (False for the leakage demos and the party ablation) and `selected`.
* **The released model is the run `full_logreg` tagged `selected=True`**; it also holds the test metrics and `model_card.json`.

## Reproduce results

```bash
python -m src.pipeline
```
Seed 42, pinned packages and the official data splits make the run deterministic. You should get back:

| Check | Expected value |
|---|---|
| Rows after cleaning (train / val / test) | 10,240 / 1,277 / 1,262 |
| Selected model | `full_logreg` (C = 0.5) |
| Validation PR-AUC (released model) | 0.707 |
| Test PR-AUC (95% CI) | 0.649 (0.607–0.692) |
| Test ROC-AUC | 0.705 |
| Test precision in top 20% | 0.698 (random: 0.437) |
| Tests | `python -m pytest` → 15 passed |

## Project by week

The work follows the module sessions; each week's in-class activities are answered in [`weeks/`](weeks/README.md):
[Week 1](weeks/week01_project_initiation/README.md) ·
[Week 3](weeks/week03_solution_design/README.md) ·
[Week 5](weeks/week05_implementation/README.md) ·
[Week 7](weeks/week07_evaluation/README.md) ·
[Week 9](weeks/week09_documentation/README.md) ·
[Week 11](weeks/week11_submission/README.md)

## Structure

```
├── config.yaml                  all paths, parameters and business assumptions
├── src/
│   ├── data/        ingest.py · clean.py (validation gate, cleaning, leak-free speaker record)
│   ├── features/    build_features.py
│   ├── models/      train.py (experiments, selection, test, MLflow) · predict.py (scoring + explanations)
│   ├── evaluation/  metrics.py · latency.py
│   ├── monitoring/  drift.py
│   ├── visualization/plots.py
│   └── pipeline.py  one command end to end
├── app/streamlit_app.py         web application
├── api/main.py                  REST API
├── tests/                       pytest (data rules, leakage, metrics, API)
├── notebooks/                   00_run_project.ipynb (run everything) · 01_eda.ipynb (exploration)
├── weeks/                       week-by-week deliverables
├── docs/                        how-to-run, model card, data dictionary, assumptions, runbook, change log, video script
├── reports/                     figures/ (charts, diagrams, screenshots) · results/ (metric tables)
└── tools/                       screenshots, weekly Git history script
```

## Outputs after running the pipeline

| File | Content |
|---|---|
| `reports/results/validation_results.csv` | all 8 experiments incl. leakage demos and train/val gap |
| `reports/results/test_results.csv` | one-time test results with bootstrap CIs and business value |
| `reports/results/fairness_by_party.csv` · `subjects_test.csv` | fairness and topic analysis |
| `reports/results/drift_report.csv` · `latency.json` | monitoring and performance |
| `models/claimcheck_model.joblib` · `model_card.json` | released model and its thresholds |
| `mlflow.db` | all runs (`mlflow ui --backend-store-uri sqlite:///mlflow.db`, needs `pip install mlflow`) |

## Disclaimer
Triage aid evaluated on a public research dataset. It never decides whether a claim is true.
