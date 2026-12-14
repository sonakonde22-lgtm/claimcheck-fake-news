# Model card: ClaimCheck v1.0 (`full_logreg`)

Format after Mitchell et al. (2019). Machine-readable version: `models/model_card.json`.

## Intended use
* **Use:** order the weekly queue of claims a fact-checking desk will verify, and show why each claim scored high.
* **Users:** trained fact-checkers and editors.
* **Out of scope:** publishing automatic "true/false" verdicts to readers; moderating or removing content; judging
  people or parties; any non-English or non-political text; decisions without human review.

## Model
Logistic regression (C = 0.5) on: TF-IDF of the statement (word 1–2-grams, character 3–5-grams), topic tags, venue,
speaker job and state (top categories, one-hot), and the speaker's track record of verdicts **in the training data
only** (out-of-fold for training rows). Party is deliberately **not** an input.
Priority bands: HIGH ≥ 0.62 (top 20% on validation), MEDIUM ≥ 0.42 (median), else LOW.

## Data
LIAR-PLUS train split (10,240 PolitiFact claims, 2007–2016, US politics). Target: pants-fire / false / barely-true = 1.

## Performance (test split, 1,262 claims, used once)
| Metric | Value (95% bootstrap CI) | Random |
|---|---|---|
| Precision in top 20% | 69.8% (63.5–75.0%) | 43.7% |
| PR-AUC | 0.649 (0.607–0.692) | 0.437 |
| ROC-AUC | 0.705 (0.677–0.732) | 0.500 |
| Recall in top 20% | 31.9% | 20% |
| 6-class accuracy | 27.7% | 20.8% (majority class) |

## Limitations
* Two in three false claims are still outside a 20% queue (recall 32%); the tool ranks, it does not find everything.
* Train PR-AUC 0.85 vs validation 0.71: the model memorises wording; it generalises less than the training score suggests.
* Data has no dates: the speaker track record may contain verdicts that came later than the claim, and performance on
  today's claims is unknown. New speakers (16% of test) get no track-record signal.
* Speaker names inside statements (e.g. "Walker") act as signals; the model partly learns *who* is talked about.
* US claims from 2007–2016 only; a German newsroom would need German training data.

## Fairness
Party is excluded, but it is reflected through other inputs. On test, true claims by Republican speakers are flagged
16% of the time vs 6% for Democrats; base rates in this dataset differ (46% vs 33% false), partly reflecting which
claims PolitiFact chose to check. Adding party widens the gap (18% vs 4%). Mitigation: party stays out; the gap is
reported each release; a flag only changes *the order of checking*, never the verdict.

## Leakage demos (never deploy)
| Variant | Validation PR-AUC | Why it is invalid |
|---|---|---|
| dataset credit-history counts (raw) | 0.821 | counts include the claim's own verdict |
| same counts minus own verdict | 0.829 | which count was decremented reveals the label |
| + journalist's justification text | 0.699 | written during the fact-check, unavailable at triage |
