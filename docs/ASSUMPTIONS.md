# Assumptions & known data limitations (10 December 2026: re-check every release)

| # | Assumption / limitation | Affects | Where |
|---|---|---|---|
| A1 | The desk sees 250 check-worthy claims a week and can verify 20% (50) | business value, priority bands | `config.yaml: business` |
| A2 | A full fact-check takes ~3 researcher hours at €45/h | hours and € figures | `config.yaml: business` |
| A3 | "Likely false" = pants-fire, false, barely-true (common LIAR practice) | target | `config.yaml: labels` |
| A4 | Validation and test splits resemble future claims | all results | limitation: no dates in LIAR |
| A5 | A speaker's verdicts in the training data are a fair proxy for their track record | history features | may include later verdicts (no dates) |
| L1 | PolitiFact chooses which claims to check (selection bias) | base rates by party/topic | report, model card |
| L2 | US politics 2007–2016, English only | generalisation | pilot must validate |
| L3 | Licence: research use only | commercial deployment would need new data | README |
