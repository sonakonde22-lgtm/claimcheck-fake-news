# Video demo script (target 4:30, screen recording with your voice)

Run `python -m src.pipeline` once beforehand; start the app and API before recording. Speak in your own words.

| Time | Screen | Say |
|---|---|---|
| 0:00–0:30 | README top | Problem: a fact-checking desk can verify only 1 in 5 claims. ClaimCheck ranks claims so the riskiest are checked first. It never decides what is true. |
| 0:30–1:00 | `weeks/README.md`, then Week 1 problem statement | Built week by week; success metric: ≥ 60% false claims in the top 20% vs 44% random. |
| 1:00–1:40 | Terminal: `python -m src.data.clean` | Data: LIAR-PLUS, 12.8k PolitiFact verdicts. Show the validation table: invalid rows, duplicates across splits. |
| 1:40–2:20 | `weeks/week05_implementation` leakage paragraph + `fig_model_comparison.png` | Key lesson: the dataset's history columns contain the answer: 0.83 with leakage, 0.71 honest. Show the test that guards it (`pytest -v`). |
| 2:20–3:30 | App: Check a claim (example) → signals; Triage queue (sliders); Learn to spot (one guess) | Probability, priority, reasons. Queue: ~70% of the checked claims are false vs 44% random. |
| 3:30–3:55 | API docs `/docs` → Try it out, or curl | Same model available to a newsroom CMS; ~0.1 s per claim. |
| 3:55–4:30 | App: Model insights (fairness + drift) | Fairness gap by party and why party is excluded; drift monitor; verdict: an 8-week pilot. |
