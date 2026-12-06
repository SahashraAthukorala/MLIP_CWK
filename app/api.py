"""
api.py - FastAPI service that serves the chosen model 

"""
from __future__ import annotations

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # "src" is importable when run from anywhere
from src import config, registry        # noqa: E402



# Q5.6 Request schema - the input data for the model is a list of train-stop events

class TrainEvent(BaseModel):
    origin: str = Field(..., examples=["KGX"])
    dest: str = Field(..., examples=["EDB"])
    location: str = Field(..., examples=["YRK"])
    dwell_time: Optional[float] = Field(None, ge=0, examples=[4.0],
                                        description="minutes; may be missing")
    on_train_bookings: float = Field(..., ge=0, examples=[120])
    on_train_forecast: float = Field(..., ge=0, examples=[110.5])
    off_train_bookings: float = Field(..., ge=0, examples=[60])
    # Weather is optional: it adds < 0.01 PR-AUC (notebook 02, Q5.5), so a missing value is filled
    # by the model's own imputer (training median / most common value, Q3.1)
    temp: Optional[float] = Field(None, examples=[12.3])
    feels_like: Optional[float] = Field(None, examples=[11.2])
    temp_min: Optional[float] = Field(None, examples=[11.0])
    temp_max: Optional[float] = Field(None, examples=[13.4])
    pressure: Optional[float] = Field(None, examples=[1012])
    humidity: Optional[float] = Field(None, ge=0, le=100, examples=[80])
    wind_speed: Optional[float] = Field(None, ge=0, examples=[4.6])
    rain_1h: Optional[float] = Field(None, ge=0, examples=[0.0])
    snow_1h: Optional[float] = Field(None, ge=0, examples=[0.0])
    clouds_all: Optional[float] = Field(None, ge=0, le=100, examples=[75])
    weather_main: Optional[str] = Field(None, examples=["Clouds"])
    month: str = Field(..., examples=["November"])
    day: str = Field(..., examples=["Friday"])
    location_hour: int = Field(..., ge=0, le=23, examples=[17])
    location_part_of_day: str = Field(..., examples=["Evening"])
    origin_part_of_day: str = Field(..., examples=["Noon"])
    dest_part_of_day: str = Field(..., examples=["Evening"])
    train_route_id: str = Field(..., examples=["E"])
    train_service: int = Field(..., ge=0, examples=[23])


class Prediction(BaseModel):
    incident_probability: float
    is_incident: bool
    threshold: float
    model_version: str



# Q5.6 Load the live model once at start up

MODEL, META = registry.load()      # the version named in models/LATEST
app = FastAPI(title="TNR Train Incident Prediction API",
              description="Predicts whether a train-stop event will cause an avoidable delay incident.",
              version=META["model_version"])


# Q5.7 Log every request so the deployed model can be monitored
def _log(rows: pd.DataFrame, proba, labels):
    """Append each request + prediction to logs/predictions.csv (for monitoring)."""
    config.LOGS.mkdir(parents=True, exist_ok=True)
    out = rows.copy()
    out.insert(0, "timestamp_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out["incident_probability"] = proba
    out["is_incident"] = labels
    out["model_version"] = META["model_version"]
    out.to_csv(config.PREDICTION_LOG, mode="a", index=False,
               header=not config.PREDICTION_LOG.exists(), quoting=csv.QUOTE_MINIMAL)


def _predict(events: List[TrainEvent]) -> List[Prediction]:
    rows = pd.DataFrame([e.model_dump() for e in events])[config.MODEL_INPUT_COLUMNS]
    try:
        proba = MODEL.predict_proba(rows)[:, 1]
    except Exception as exc:  # pragma: no cover - surfaced to the caller as HTTP 422
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")
    labels = proba >= META["threshold"]
    _log(rows, proba, labels)
    return [Prediction(incident_probability=round(float(p), 4), is_incident=bool(l),
                       threshold=META["threshold"], model_version=META["model_version"])
            for p, l in zip(proba, labels)]


# Q5.6 Endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model": META["model_name"], "model_version": META["model_version"],
            "threshold": META["threshold"], "trained_utc": META["created_utc"]}


@app.post("/predict", response_model=Prediction)
def predict(event: TrainEvent):
    return _predict([event])[0]


@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(events: List[TrainEvent]):
    if not events:
        raise HTTPException(status_code=400, detail="Send at least one event.")
    return _predict(events)
