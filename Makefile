.PHONY: install pipeline test app api mlflow clean
install:  ; pip install -r requirements.txt
pipeline: ; python -m src.pipeline
test:     ; python -m pytest -v
app:      ; streamlit run app/streamlit_app.py
api:      ; uvicorn api.main:app --reload --port 8000
mlflow:   ; mlflow ui --backend-store-uri sqlite:///mlflow.db
clean:    ; rm -rf data/processed/*.parquet mlflow.db models/*.joblib models/*.json reports/results/*
