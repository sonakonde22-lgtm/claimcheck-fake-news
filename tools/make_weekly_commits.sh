#!/usr/bin/env bash
# Recreate the Git history week by week (Week 1 -> Week 11) under YOUR git identity.
# Run once, in the unzipped project folder, BEFORE pushing to GitHub:
#     git config --global user.name  "Your Name"
#     git config --global user.email "you@example.com"
#     bash tools/make_weekly_commits.sh
#     git remote add origin https://github.com/<you>/claimcheck-fake-news.git
#     git branch -M main && git push -u origin main --tags
set -e
cd "$(dirname "$0")/.."
if [ -d .git ]; then echo "A .git folder already exists - aborting so nothing is overwritten."; exit 1; fi
git init -q
commit () { git add -- "$@" 2>/dev/null || true; git commit -q -m "$MSG" && git tag "$TAG" && echo "committed $TAG: $MSG"; }

TAG=week-01 MSG="Week 1: project initiation - problem statement, stakeholders, MoSCoW, risks" \
  commit weeks/README.md weeks/week01_project_initiation

TAG=week-03 MSG="Week 3: solution design - data flow, source audit, model plan, stack, repo skeleton" \
  commit weeks/week03_solution_design docs/diagrams config.yaml .gitignore requirements.txt \
         data/raw/.gitkeep data/processed/.gitkeep models/.gitkeep src/__init__.py src/config.py

TAG=week-05 MSG="Week 5: implementation - ingest, validation, cleaning, leak-free features, baselines, challengers, MLflow, tests" \
  commit weeks/week05_implementation src/data src/features src/models/__init__.py src/models/train.py \
         src/evaluation src/pipeline.py notebooks tests/__init__.py tests/conftest.py tests/test_data.py \
         tests/test_features_metrics.py data/raw/manifest.csv

TAG=week-07 MSG="Week 7: evaluation - test results, business case, fairness, drift, latency; app + API" \
  commit weeks/week07_evaluation src/models/predict.py src/monitoring src/visualization app api \
         tests/test_app_api.py reports/results reports/figures models/model_card.json tools/app_screenshots.py \
         tools/render_code_screenshots.py

TAG=week-09 MSG="Week 9: documentation - README, data dictionary, model card, runbook, change log, CI, run scripts" \
  commit weeks/week09_documentation README.md docs .github Makefile run_all.sh run_all.bat tools/make_weekly_commits.sh

TAG=week-11 MSG="Week 11: submission - report and remaining files" \
  commit .
git log --oneline --decorate
