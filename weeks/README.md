# The project, week by week

The project was built in the order of the M516 sessions. Each folder holds the
results of that week's four in-class activities (answered for ClaimCheck), the
code that week produced, and the progress presentation you give at the start of
the *next* session.

| Week | Session | Folder | Main output | Presented in |
|---|---|---|---|---|
| 1 | Project Initiation | [`week01_project_initiation`](week01_project_initiation/README.md) | One-page plan: problem, stakeholders, MoSCoW, MVP, risks | Week 3 |
| 3 | Solution Design | [`week03_solution_design`](week03_solution_design/README.md) | Data-flow diagram, source audit, model plan, stack | Week 5 |
| 5 | Solution Implementation | [`week05_implementation`](week05_implementation/README.md) | Pipeline in `src/`, baseline + challengers, MLflow, tests | Week 7 |
| 7 | Solution Evaluation | [`week07_evaluation`](week07_evaluation/README.md) | Test results, business case, fairness, drift, verdict | Week 9 |
| 9 | Project Documentation | [`week09_documentation`](week09_documentation/README.md) | README, data dictionary, model card, runbook, change log | — |
| 11 | Submission | [`week11_submission`](week11_submission/README.md) | Report, repository, video checklist | — |

To recreate the Git history in this order under your own name, run
`bash tools/make_weekly_commits.sh` once in a fresh folder (see
[`docs/HOW_TO_RUN.md`](../docs/HOW_TO_RUN.md)). Each week becomes one commit with a tag (`week-01` … `week-11`).
