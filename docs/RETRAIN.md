# Retrain & handover runbook

| Area | Owner (fill in) |
|---|---|
| Model & pipeline | `<data scientist>` |
| Weekly queue & pilot metrics | `<head of fact-checking desk>` |
| Fairness review (monthly) | `<editor-in-chief>` |

## Retrain from a clean checkout
```bash
pip install -r requirements.txt
python -m src.pipeline --force-download     # fresh data → new hashes in data/raw/manifest.csv
python -m pytest -v                          # must pass, incl. leakage tests
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare the new selected run with the released one
```
Release only if test precision@20% is not lower than the released model's **and** the party gap in
`fairness_by_party.csv` has not widened. Then update `docs/MODEL_CARD.md`, `docs/CHANGELOG.md`, tag the commit.

## When to retrain
Monthly, or when `python -m src.monitoring.drift` raises an alert (score PSI > 0.25 or OOV rate > 35%),
or when the desk's realised queue precision drops below 55% for two weeks.

## Known failures and first fixes
| Symptom | Cause | First fix |
|---|---|---|
| `DataValidationError: expected 16 columns` | upstream file format changed | update `COLUMNS` in `src/data/clean.py` |
| `… unknown labels` | label names changed | update `labels` in `config.yaml` (keep values quoted) |
| PR-AUC suddenly > 0.8 | leakage re-introduced (history columns or justification) | check `model_frame()` arguments; run tests |
| App: "No trained model found" | pipeline not run | `python -m src.pipeline` |
| MLflow file-store error | MLflow ≥ 3 | keep the SQLite URI in `config.yaml` |
