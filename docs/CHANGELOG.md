# Change log

Format: date · what changed · why · effect on the metric (validation PR-AUC of the released model unless noted).
Adjust dates to your own commits.

| Week | What changed | Why | Effect |
|---|---|---|---|
| 9 | Venue text normalised (trailing "." removed) | "speech" and "speech." were separate categories | val 0.708 → 0.707 (noise); test precision@20% 68.7% → 69.8% |
| 7 | Explanation groups the 6 track-record features into one line | per-count contributions of standardised features confused users | none (display only) |
| 7 | Missing speaker excluded from track record | "unknown" was treated as one prolific speaker | small; correct "new speaker" flag |
| 5 | Speaker track record rebuilt from training labels (out-of-fold) | "corrected" dataset counts still leaked the label (GBM val PR-AUC 0.829) | GBM 0.829 → 0.671 (honest) |
| 5 | Claims repeated from earlier splits removed (7 val, 5 test) | test must not contain training claims | test set 1,267 → 1,262 |
| 5 | Labels quoted in `config.yaml` | YAML read `true`/`false` as booleans → 36% "unknown labels" | pipeline runs |
| 5 | Default CSV quoting when reading TSV | `QUOTE_NONE` created ~60 phantom rows | train rows 10,300 → 10,242 |
