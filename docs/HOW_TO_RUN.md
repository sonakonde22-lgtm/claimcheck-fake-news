# How to run everything (step by step)

Total time: about 15 minutes the first time (mostly installing packages and the ~5-minute pipeline).

## 0. What you need

* **Python 3.11 to 3.15**. Check in a terminal: `python --version` (Windows) or `python3 --version` (macOS).
  If missing: install from https://www.python.org/downloads/ (Windows: tick **"Add python.exe to PATH"**).
* Internet access (the pipeline downloads ~9 MB of data from GitHub).
* Optional: Git (https://git-scm.com) and VS Code.

## 1. Unzip and open a terminal in the project folder

* **Windows:** unzip `claimcheck-fake-news.zip`, open the folder, click the address bar, type `cmd`, press Enter.
* **macOS:** unzip, then in Terminal type `cd ` (with a space), drag the folder into the window, press Enter.

## 2. Fastest way: one script

| Windows | macOS / Linux |
|---|---|
| double-click `run_all.bat` (or type `run_all.bat`) | `bash run_all.sh` |

It creates a virtual environment, installs packages, runs the pipeline and the tests. Then continue with step 5.

## 3. Manual way (what the script does)

**Windows (cmd):**
```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
You know the environment is active when the prompt starts with `(.venv)`. Activate it again in every new terminal.

## 4. Run the pipeline and the tests

```bash
python -m src.pipeline      # downloads data, cleans it, trains 8 experiments, tests once, figures (~5 min)
python -m pytest -v         # expect: 15 passed
```
The end of the pipeline prints the test-set table; the released model should show PR-AUC ≈ 0.649.

Individual steps, if you want to show them one at a time (e.g. in the video):
```bash
python -m src.data.ingest          # Week 5: download + SHA-256 manifest
python -m src.data.clean           # Week 5: validation gate + cleaning (prints the data-quality table)
python -m src.models.train         # Week 5/7: train, select, test, MLflow
python -m src.monitoring.drift     # Week 7: drift checks
python -m src.evaluation.latency   # Week 7: latency
python -m src.visualization.plots  # figures for the report
```

## 5. Start the web app

```bash
streamlit run app/streamlit_app.py
```
Your browser opens http://localhost:8501. Try:
1. **Check a claim**: pick an example or paste a claim → *Assess claim* → probability, priority and the signals behind it.
2. **Triage queue**: move the sliders; upload your own CSV with a `statement` column (optional: `speaker`, `subjects`, `context`).
3. **Learn to spot**: guess real claims and compare your score with the model's.
4. **Model insights**: test results, fairness by party, topics, drift.

Stop it with `Ctrl + C` in the terminal.

## 6. Start the REST API (second terminal, environment activated)

```bash
uvicorn api.main:app --port 8000
```
* Interactive docs: http://localhost:8000/docs → `POST /predict` → *Try it out* → *Execute*.
* From a terminal (macOS/Linux):
  ```bash
  curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
       -d '{"statement": "Says the governor cut school funding by 50 percent.", "subjects": "education", "context": "a tv ad"}'
  ```
* Windows PowerShell:
  ```powershell
  Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" `
    -Body '{"statement": "Says the governor cut school funding by 50 percent."}'
  ```

## 7. Look at the experiments in MLflow (optional)

```bash
pip install mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://localhost:5000 → experiment **claimcheck-fake-news** → compare runs (the leakage demos are tagged `deployable=False`).

## 8. Score your own list of claims from the command line

```bash
python -m src.models.predict --statement "Says crime has doubled in every big city since 2020." --context "a tweet"
python -m src.models.predict --csv my_claims.csv --out ranked.csv
```

## 9. Put it on GitHub with a week-by-week history

```bash
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
bash tools/make_weekly_commits.sh          # Windows: run it in "Git Bash"
git remote add origin https://github.com/<you>/claimcheck-fake-news.git
git branch -M main
git push -u origin main --tags
```
Create the empty repository on github.com first (no README). Put the link on the report's title page.

## 10. Update the report

Open `reports/M516_Project_Report.docx`, replace the yellow placeholders (name, ID, GitHub link, video
link, date), then *File → Save as → PDF*. If your results differ (e.g. different package versions),
update the numbers from `reports/results/test_results.csv`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | use `py -3` instead, or reinstall Python with "Add to PATH" |
| `No matching distribution found` during `pip install` | your Python is too old/new: use 3.11–3.15, or remove the `==version` pins in `requirements.txt` |
| `running scripts is disabled` (PowerShell) | use `cmd` instead, or `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| App says "No trained model found" | run `python -m src.pipeline` first |
| `ConnectionError` while downloading | check internet/VPN; re-run; cached files are reused |
| Port already in use | `streamlit run app/streamlit_app.py --server.port 8502` / `uvicorn api.main:app --port 8001` |
| `mlflow: command not found` | `pip install mlflow` (the full package includes the UI) |
