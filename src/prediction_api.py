
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.driver_stats import get_driver_names, get_driver_stats
from src.race_prediction import predict_race

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_random_forest_pipeline.joblib"
CONFIG_PATH = BASE_DIR / "models" / "final_model_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    CONFIG = json.load(file)

MODEL = joblib.load(MODEL_PATH)
FEATURES = CONFIG["features"]
THRESHOLD = CONFIG["decision_threshold"]

app = FastAPI(
    title="F1 Race Result Predictor API",
    description="Machine Learning API for predicting Formula 1 Top 3 finishes.",
    version="1.0.0",
)


class PredictionInput(BaseModel):
    grid: int = Field(ge=1, le=30)
    best_qualifying_time: float = Field(gt=0)
    driver_avg_finish: float = Field(ge=1)
    driver_last_3_avg: float = Field(ge=1)
    driver_last_3_points_avg: float = Field(ge=0)
    driver_previous_points: float = Field(ge=0)

class RaceParticipant(BaseModel):
    driver_name: str = Field(min_length=1)
    grid: int = Field(ge=1, le=30)
    best_qualifying_time: float = Field(
        gt=0,
        allow_inf_nan=False,
    )


class RacePredictionInput(BaseModel):
    participants: list[RaceParticipant] = Field(
        min_length=3,
        max_length=30,
    )

@app.get("/")
def root():
    return {
        "message": "F1 Race Result Predictor API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "config_exists": CONFIG_PATH.exists(),
        "model_loaded": MODEL is not None,
    }


@app.get("/drivers")
def drivers():
    return {
        "total": len(get_driver_names()),
        "drivers": get_driver_names(),
    }


@app.get("/drivers/{driver_name}/stats")
def driver_statistics(driver_name: str):
    try:
        stats = get_driver_stats(driver_name)

        return {
            "driver": driver_name,
            "statistics": stats,
        }

    except ValueError:
        raise HTTPException(
            status_code=404,
            detail=f"Driver not found: {driver_name}",
        )


@app.post("/predict")
def predict(data: PredictionInput):
    input_data = data.model_dump()

    input_df = pd.DataFrame(
        [[input_data[feature] for feature in FEATURES]],
        columns=FEATURES,
    )

    probability = float(MODEL.predict_proba(input_df)[0][1])
    prediction = int(probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "result": "Top 3" if prediction == 1 else "Not Top 3",
        "top_3_probability": round(probability, 4),
        "decision_threshold": THRESHOLD,
        "model": CONFIG["model_name"],
    }


@app.post("/predict-race")
def race_prediction(data: RacePredictionInput):

    participants = [
        participant.model_dump()
        for participant in data.participants
    ]

    try:
        results = predict_race(
            participants=participants,
            model=MODEL,
            features=FEATURES,
            threshold=THRESHOLD,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    podium_candidates = [
        result
        for result in results
        if result["podium_candidate"]
    ]

    return {
        "model": CONFIG["model_name"],
        "decision_threshold": THRESHOLD,
        "total_participants": len(participants),
        "podium_candidates": podium_candidates,
        "driver_rankings": results,
    }

from src.prediction_api_v2 import router as v2_router

app.include_router(v2_router)