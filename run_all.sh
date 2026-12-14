#!/usr/bin/env bash
# One-click setup + run for macOS / Linux.  Usage:  bash run_all.sh
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt
python -m src.pipeline            # data -> model -> results (about 5 minutes)
python -m pytest -q               # all tests should pass
echo ""
echo "Done. Start the app with:   source .venv/bin/activate && streamlit run app/streamlit_app.py"
echo "Start the API with:         source .venv/bin/activate && uvicorn api.main:app --port 8000"
