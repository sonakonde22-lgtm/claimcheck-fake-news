# Week 3 — Solution Design

## Section 1 · Target and data-flow diagram

| | |
|---|---|
| **Target variable** | `y = 1` if PolitiFact rated the claim *pants-fire, false or barely-true*, else `0` (half-true, mostly-true, true). Kept: the 6-way label for comparison with the literature. |
| **Granularity** | One row = one claim (statement by one speaker in one venue). |
| **When it must be predicted** | When the claim enters the desk's inbox, i.e. **before** any fact-check exists. |
| **Evaluation data** | Official LIAR test split (1,262 claims after cleaning), touched once at the end. |
| **Baseline the metric is computed against** | Random selection = base rate (43.7% false); text-only logistic regression. |

Five components (diagram: [`docs/diagrams/architecture.dot`](../../docs/diagrams/architecture.dot) → `reports/figures/fig_architecture.png`):

| Component | Choice | What moves / how often |
|---|---|---|
| Ingestion | `requests` from GitHub raw | 3 TSV files, on every retrain (monthly) |
| Storage | `data/raw` (read-only TSV) → `data/processed` (Parquet) | cleaned tables, per pipeline run |
| Processing | pandas + scikit-learn transformers | feature matrix, per run |
| Modelling | scikit-learn, MLflow | params/metrics per run; released model per release |
| Serving | Streamlit app (desk), FastAPI (CMS) | ranked queue weekly; single claims in real time |

![architecture](../../reports/figures/fig_architecture.png)

## Section 2 · Source audit

| Source | Type | Completeness | Consistency | Timeliness | Accuracy | Licence / legal |
|---|---|---|---|---|---|---|
| LIAR-PLUS (Alhindi et al., 2018) on GitHub | Open dataset | 🟡 job missing 28%, state 22% | 🟡 venue spelled many ways; 12 claims repeated across splits | 🔴 claims 2007–2016, no dates | 🟢 labels by professional journalists | Research use only; claims by public figures; no private persons → GDPR risk low |

**Feature availability at prediction time (the leakage check):**

| Field | Known when the claim arrives? | Decision |
|---|---|---|
| statement, subjects, venue, speaker job/state | ✅ yes | use |
| speaker's earlier verdicts | ✅ yes, *if* built from earlier checks only | rebuild from training labels |
| dataset's credit-history counts | ❌ include this claim's own verdict | exclude (leakage demo only) |
| justification (journalist's ruling text) | ❌ written during the fact-check | exclude (leakage demo only) |
| party | ✅ yes, but sensitive | exclude (fairness decision), test as ablation |

## Section 3 · Model plan

| | |
|---|---|
| Problem type | Binary classification used as **ranking** (top-k selection under capacity) |
| Naive baseline | Predict the base rate → random order |
| Statistical baseline | TF-IDF of the statement + logistic regression |
| Challenger 1 | Logistic regression on text + topic/venue/job/state + speaker track record |
| Challenger 2 | Gradient boosting (HistGradientBoosting) on compressed text + same metadata |
| Expected winner (Week 3 guess) | Gradient boosting, because it captures interactions between speaker record and topic. *(Week 7 update: after the leakage fix, logistic regression won. See week07.)* |
| Gain that justifies a challenger | ≥ +0.01 validation PR-AUC over the simpler model (otherwise keep the simpler one) |
| Trade-off that matters most | **Explainability vs accuracy**: researchers must see *why* a claim was ranked high |

## Section 4 · Stack

| Layer | Tool | Reason | Build / buy / open source |
|---|---|---|---|
| Language | Python 3.11+ | known, ML ecosystem | open source |
| Data | pandas, Parquet | simple, typed, fast | open source |
| ML | scikit-learn | baselines to boosting in one API | open source |
| Tracking | MLflow (SQLite) | runs comparable, no server | open source |
| App | Streamlit | UI in pure Python | open source |
| API | FastAPI + uvicorn | auto docs, validation | open source |
| Tests / CI | pytest, GitHub Actions | runs on every push | open source |
| Pipeline code | own | — | build |

Repository sketch and `.gitignore` decided this week (data, `mlflow.db`, `models/*.joblib`, `.env`, caches).

## Code produced this week
`config.yaml`, `.gitignore`, `requirements.txt`, folder skeleton, `docs/diagrams/*.dot`.

## Progress presentation (given in Week 5)
1. Data-flow diagram with the five components.
2. Leakage table: the two fields I refuse to use, and why.
3. Model plan: baselines, challengers, required gain.
