"""ClaimCheck REST API - lets a newsroom CMS or chat bot send claims for triage.

Run:   uvicorn api.main:app --reload --port 8000
Docs:  http://localhost:8000/docs  (interactive Swagger UI)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.predict import load_released, score, score_one  # noqa: E402

app = FastAPI(title="ClaimCheck API", version="1.0",
              description="Ranks political claims by how likely they are to be false, so a fact-checking "
                          "desk can check the riskiest first. Triage aid only - NOT a verdict.")


class Claim(BaseModel):
    statement: str = Field(..., min_length=10, max_length=1000,
                           examples=["Says the state cut education funding by 20 percent."])
    speaker: str | None = Field(None, examples=["scott-walker"])
    subjects: str | None = Field(None, description="comma-separated tags", examples=["education,state-budget"])
    context: str | None = Field(None, examples=["a tv ad"])
    job: str | None = None
    state: str | None = None


class Batch(BaseModel):
    claims: list[Claim] = Field(..., min_length=1, max_length=500)


@app.get("/health")
def health() -> dict:
    card = load_released().card
    return {"status": "ok", "model": card["model"], "trained_utc": card["trained_utc"]}


@app.post("/predict")
def predict(claim: Claim) -> dict:
    t0 = time.perf_counter()
    try:
        res = score_one(claim.statement, **claim.model_dump(exclude={"statement"}))
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    res["latency_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    res["disclaimer"] = "Priority for human fact-checking, not a judgement of truth."
    return res


@app.post("/triage")
def triage(batch: Batch) -> dict:
    """Rank a batch of claims; the top of the list should be checked first."""
    df = pd.DataFrame([c.model_dump() for c in batch.claims])
    ranked = score(df).sort_values("p_likely_false", ascending=False).reset_index(names="input_index")
    return {"ranked": ranked[["input_index", "statement", "p_likely_false", "priority"]]
            .to_dict(orient="records")}
