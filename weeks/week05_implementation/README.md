# Week 5 — Solution Implementation

## Section 1 · Layout and module map

Standard folders: `data/raw`, `data/processed`, `src/`, `notebooks/`, `models/`, `tests/`.

| Week 3 component | Module |
|---|---|
| Ingestion | `src/data/ingest.py` |
| Storage + cleaning | `src/data/clean.py` → `data/processed/*.parquet` |
| Processing | `src/features/build_features.py` |
| Modelling | `src/models/train.py`, `src/evaluation/metrics.py` |
| Serving | `src/models/predict.py`, `app/streamlit_app.py`, `api/main.py` |

**Notebook → src:** the exploration cell that split `subjects` on commas and counted false rates per topic in
`notebooks/01_eda.ipynb` became `split_subjects()` in `build_features.py` and `subject_table()` in `train.py`.
All paths and parameters live in `config.yaml`; nothing in `src/` is hard-coded.

## Section 2 · Pipeline steps

| Step | Command | Writes |
|---|---|---|
| fetch | `python -m src.data.ingest` | `data/raw/*.tsv`, `data/raw/manifest.csv` (SHA-256) |
| validate + clean | `python -m src.data.clean` | `data/processed/{train,val,test}.parquet`, `speaker_history.parquet`, `reports/results/data_validation.csv` |
| train + evaluate | `python -m src.models.train` | `models/claimcheck_model.joblib`, `models/model_card.json`, `reports/results/*.csv`, `mlflow.db` |

* **Stop rule:** wrong column count, fewer than 500 rows, or more than 1% unknown labels → `DataValidationError`.
* **Missing values:** empty job/state/venue → category `unknown` (missing is information); rows with empty statement or invalid label are dropped (2 rows).
* **Found and fixed:** reading the files without CSV quoting creates ~60 phantom rows; 7 validation and 5 test claims repeat a training claim and were removed.
* **Feature availability:** every feature is listed in `src/features/build_features.py` with when it is known.
* **Split:** LIAR has no dates, so time-based splitting is impossible. I use the **official** train / validation / test split (as in Wang, 2017) and state this as a limitation.

## Section 3 · Validation design

| | |
|---|---|
| Folds | Official train (10,240) / validation (1,277); plus 5-fold stratified CV on train for stability (mean ± std). (Walk-forward folds need dates, which LIAR does not have.) |
| Final hold-out | Test split (1,262), used **once**, after model selection |
| Iteration 1 | Baselines: naive + text-only LR |
| Iteration 2 | Add feature group: topic, venue, job, state, speaker track record |
| Iteration 3 | Compare a different model: gradient boosting |
| Tuning | One hyperparameter (LR regularisation C ∈ {0.25 … 4}), grid search on validation, budget < 5 min |

**Leakage found while implementing (key learning):** the dataset's credit-history counts include the claim's own
verdict. Subtracting it is *not* enough: gradient boosting learned which count had been decremented and scored
0.83 PR-AUC. The fix is a speaker track record built only from training labels (out-of-fold for training rows);
`tests/test_data.py::test_track_record_never_contains_own_label` guards it.

## Section 4 · Reproducibility

| Item | Decision |
|---|---|
| `.gitignore` | data files, `mlflow.db`, `models/*.joblib`, `.env`, caches |
| Secrets | none needed; would go in `.env` (ignored) |
| Data versioning | read-only raw snapshots + SHA-256 per file in `data/raw/manifest.csv` |
| MLflow per run | params (C, history source, justification flag), metrics (val PR-AUC, ROC-AUC, precision@20%, CV mean/std, fit time), tags (deployable, selected), artefact (model card) |
| Dependencies | pinned in `requirements.txt` |
| Seed | `random_seed: 42` in `config.yaml` |

## Code produced this week
`src/data/*`, `src/features/*`, `src/models/train.py`, `src/evaluation/metrics.py`, `notebooks/01_eda.ipynb`, `tests/test_data.py`, `tests/test_features_metrics.py`.

## Progress presentation (given in Week 7)
1. Pipeline steps and the validation gate (show `data_validation.csv`).
2. The leakage story: 0.83 → 0.71 PR-AUC once fixed.
3. First MLflow runs: baseline vs challenger on validation.
