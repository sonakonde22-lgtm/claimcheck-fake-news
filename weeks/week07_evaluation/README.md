# Week 7 — Solution Evaluation

All numbers come from `reports/results/` after `python -m src.pipeline`.

## Section 1 · Setting the bar

| | |
|---|---|
| Primary metric | **Precision@20%**: share of false claims in the queue the desk can check. It *is* the business decision. |
| Secondary metric | **PR-AUC**: ranking quality over all cut-offs (robust if capacity changes). |
| Naive baseline | Random queue: 43.7% false |
| Existing benchmark | Wang (2017), 6-class LIAR test accuracy: 27.4% (hybrid CNN). Ours, same task: **27.7%** |

Training vs validation (overfitting gap):

| Model | Train PR-AUC | Validation PR-AUC | Gap | 5-fold CV (train) |
|---|---|---|---|---|
| Text only (LR) | 0.810 | 0.665 | 0.15 | 0.588 ± 0.018 |
| **Text + metadata (LR)** | 0.854 | **0.707** | 0.15 | 0.630 ± 0.017 |
| Text + metadata (GBM) | 0.875 | 0.671 | 0.20 | 0.619 ± 0.015 |

Expected failure segments: speakers with no track record (16% of test), topics where claims are mostly
numeric (economy, budgets), and topics with few training examples.

## Section 2 · Errors in the stakeholder's language

| Error | Meaning for the desk | Rough cost |
|---|---|---|
| False positive (true claim in the queue) | ~3 researcher hours spent confirming a true claim | ~€135 (3 h × €45) |
| False negative (false claim not checked) | Misinformation goes unanswered | Reputational, not priced; counted as "false claims missed" |

**Result on the untouched test set (released model, 95% bootstrap CI):**

| | Random queue | Released model |
|---|---|---|
| False claims in a 50-claim weekly queue | 21.8 | **34.9** (precision 69.8%, CI 63.5–75.0%) |
| Extra false claims found per week | — | **+13.1** |
| Researcher time to find as many by random checking | — | ~90 extra hours / week (≈ €194k / year at €45/h) |

**Pilot:** 8 weeks, queue shown next to the desk's own choice; business metric = false claims debunked per
researcher-week; stop rule = queue precision below 55% for two consecutive weeks, or a fairness gap (below) that widens.

**Fairness:** speaker's party (not a model input). On test, true claims by Republican speakers are flagged
16% of the time vs 6% for Democrats (base rates in this data: 46% vs 33% false). Adding party as an input widens
the gap (18% vs 4%), so party stays excluded. The gap is reported every release; flags only decide *what is
checked*, never the verdict.

## Section 3 · The solution around the model

| Check | Result |
|---|---|
| New data through the pipeline | `src/monitoring/drift.py` on 4 batches: normal week (no alert), new speakers only (PSI 0.28 → alert), one topic (PSI 0.21), off-domain tech news (OOV 38% → alert). No manual fix needed; CSV upload path tested in the app. |
| Latency | single claim with explanation ≈ 126 ms; weekly batch of 250 claims ≈ 0.06 s; model load 0.3 s |
| Running cost | runs on any existing server; ~€0 infrastructure; ≈ 2 h/month maintenance (retrain + review) |
| Drift signal | PSI of predicted scores vs validation > 0.25, or OOV rate > 35% → retraining review |

## Section 4 · Draft verdict

* **Verdict: pilot.** Use ClaimCheck to order the weekly queue for eight weeks next to the desk's own choice.
* **Chart:** `fig_capacity_curve.png`, titled *"At the desk's capacity, 7 in 10 queued claims are false, against 4 in 10 at random."*
* **Result in business units:** about 35 false claims found per 50 checks instead of 22.
* **Biggest limitation:** the data is US political claims from 2007–2016 without dates, so performance on today's claims, and in a German newsroom, is unproven. That is exactly what the pilot measures.

## Code produced this week
`src/models/predict.py`, `src/monitoring/drift.py`, `src/evaluation/latency.py`, `src/visualization/plots.py`, `app/streamlit_app.py`, `api/main.py`, `tests/test_app_api.py`, `reports/figures/*`.

## Progress presentation (given in Week 9)
1. Test results vs random and vs Wang (2017).
2. Business case and pilot design.
3. Fairness table and drift monitor.
