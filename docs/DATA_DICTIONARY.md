# Data dictionary & lineage

```
GitHub (LIAR-PLUS TSV) ─ingest.py─▶ data/raw/{train2,val2,test2}.tsv  + manifest.csv (SHA-256)
data/raw ─clean.py─▶ data/processed/{train,val,test}.parquet + speaker_history.parquet
processed ─train.py─▶ models/claimcheck_model.joblib, model_card.json, reports/results/*, mlflow.db
```

| Field | Type | Values / example | Known at triage time? | Used by released model |
|---|---|---|---|---|
| `id` | str | `11972.json` | yes | no (identifier) |
| `label` | str | pants-fire, false, barely-true, half-true, mostly-true, true | **no (outcome)** | target source |
| `y` | int | 1 = pants-fire/false/barely-true, 0 = otherwise | no | **target** |
| `label6` | int | 0–5 in the order above | no | 6-class comparison only |
| `statement` | str | "Building a wall … will take literally years." | yes | yes (TF-IDF) |
| `subjects` | str | comma-separated tags, e.g. `immigration,jobs` | yes | yes (multi-hot, tags with ≥ 5 claims) |
| `speaker` | str | slug, e.g. `rick-perry`; `unknown` if empty | yes | via track record only |
| `job` | str | lower-case; `unknown` if empty (28% of train) | yes | yes (top 40 + "other") |
| `state` | str | lower-case; `unknown` if empty (22%) | yes | yes (top 30 + "other") |
| `party` | str | republican, democrat, none, … | yes | **no (fairness decision)**; used for the fairness audit |
| `context` | str | venue, lower-case, leading "a/an/the" and trailing "." removed | yes | yes (top 40 + "other") |
| `hist_<label>` ×6 | int | speaker's verdict counts in **training** data (out-of-fold for training rows) | yes | yes (log counts, false-ish rate, no-history flag) |
| `barely_true_c` … `pants_fire_c` | int | dataset's credit history, **includes own verdict** | **no (leaks)** | no (leakage demo only) |
| `*_prior` | int | same minus own verdict | **no (still leaks)** | no (leakage demo only) |
| `justification` | str | sentences from the journalist's ruling | **no (written after)** | no (leakage demo; shown in Learn tab after guessing) |

Data quality summary: `reports/results/data_validation.csv` (2 invalid rows, 1 duplicate ID, 7 val and 5 test
claims duplicated from earlier splits, missing job/state/venue counts).
