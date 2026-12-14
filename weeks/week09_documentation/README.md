# Week 9 — Project Documentation

## Section 1 · Gaps a successor would hit first

| Gap | Tag | Where it belongs |
|---|---|---|
| How to get the data and which version produced the results | reproducibility | README + `data/raw/manifest.csv` |
| Why the dataset's history columns must never be used | knowledge gap | data dictionary + model card |
| Which commands retrain and re-release the model | handover | `docs/RETRAIN.md` |
| What the cost and capacity figures assume | audit | `docs/ASSUMPTIONS.md` |
| Who owns what | handover | `docs/RETRAIN.md` |

**Costliest gap:** the leakage in the history columns. A successor "improving" the model would re-add them and
see PR-AUC jump to 0.82. Documented in three places and guarded by a test.

## Section 2 · The two documents read first

* [`README.md`](../../README.md): Overview, Setup & data, Run, Results, Structure.
* [`docs/DATA_DICTIONARY.md`](../../docs/DATA_DICTIONARY.md): every field, plus *when it is known*.
* [`docs/MODEL_CARD.md`](../../docs/MODEL_CARD.md): intended use, limitations, out-of-scope use (*publishing automatic verdicts*).
* Retrain commands: `pip install -r requirements.txt` → `python -m src.pipeline --force-download` → `python -m pytest -v` → compare in MLflow → release.

## Section 3 · One-page stakeholder summary

**Recommendation:** pilot ClaimCheck for eight weeks to order the desk's weekly check queue.

**What was built:** a tool that reads each incoming political claim and puts the ones most likely to be false at
the top of the list, with the reasons. Researchers still decide what to check and every verdict.

**Main result:** on 1,262 claims the tool had never seen, about 70% of the claims it put in the top fifth were
false (95% range 64–75%), against 44% when picking at random. For a desk checking 50 claims a week that is
about 13 more false claims found every week.

**Biggest limitation and next step:** the training data is US claims from 2007–2016, so the pilot must confirm
the gain on today's claims before any wider rollout.

## Section 4 · Handover

* Change log: [`docs/CHANGELOG.md`](../../docs/CHANGELOG.md) (last entries: date, change, why, effect on metric).
* Traceability: the released result points to one commit (`git rev-parse HEAD`), one data version
  (SHA-256 in `data/raw/manifest.csv`), and one MLflow run (tag `selected=True`).
* Owner and first fix: see `docs/RETRAIN.md` (most likely failure: upstream file format changes → validation gate stops; update `COLUMNS` in `clean.py`).
* Out-of-date document found: the Week 3 model plan named gradient boosting as the likely winner. Week 7 showed
  logistic regression wins once the leakage is removed; the plan was annotated, not rewritten.

## Code produced this week
`README.md`, `docs/*`, `.github/workflows/ci.yml`, `Makefile`, `run_all.sh`, `run_all.bat`.
