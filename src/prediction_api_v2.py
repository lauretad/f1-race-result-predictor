
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.race_prediction_v2 import (
    RacePredictionEngineV2,
)


router = APIRouter(
    prefix="/v2",
    tags=["Prediction API V2"],
)


# --------------------------------------------------
# 1. MODEL INITIALIZATION
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_prediction_engine():

    return RacePredictionEngineV2()


# --------------------------------------------------
# 2. REQUEST SCHEMAS
# --------------------------------------------------

class RaceParticipantV2(BaseModel):

    driver_id: str = Field(
        min_length=1,
        max_length=100,
    )

    driver_name: str | None = Field(
        default=None,
        max_length=150,
    )

    constructor_id: str = Field(
        min_length=1,
        max_length=100,
    )

    grid: int = Field(
        ge=0,
        le=30,
        strict=True,
    )

    best_qualifying_time: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )


class RacePredictionRequestV2(BaseModel):

    season: int = Field(
        ge=2018,
        strict=True,
    )

    round_number: int = Field(
        ge=1,
        strict=True,
    )

    circuit_id: str = Field(
        min_length=1,
        max_length=100,
    )

    participants: list[RaceParticipantV2] = Field(
        min_length=3,
        max_length=30,
    )

    hypothetical: bool = False

    full_field_confirmed: bool = False


# --------------------------------------------------
# 3. HEALTH ENDPOINT
# --------------------------------------------------

@router.get("/health")
def health_v2():

    engine = get_prediction_engine()

    return {

        "status": "ok",

        "model_loaded": True,

        "model_version":
            engine.config["model_version"],

        "model_name":
            engine.config["model_name"],

        "feature_count":
            len(engine.features),
    }


# --------------------------------------------------
# 4. MODEL INFORMATION
# --------------------------------------------------

@router.get("/model-info")
def model_info_v2():

    engine = get_prediction_engine()

    return engine.config


# --------------------------------------------------
# 5. DATASET INFORMATION
# --------------------------------------------------

@router.get("/data-info")
def data_info_v2():

    engine = get_prediction_engine()

    return (
        engine.feature_engine
        .historical_engine
        .get_metadata()
    )


# --------------------------------------------------
# 6. HISTORICAL DATA ACCESS
# --------------------------------------------------

def get_historical_dataframe():

    engine = get_prediction_engine()

    return (
        engine.feature_engine
        .historical_engine
        .df
    )


# --------------------------------------------------
# 7. DRIVERS ENDPOINT
# --------------------------------------------------

@router.get("/drivers")
def drivers_v2():

    df = get_historical_dataframe()

    drivers = (

        df.drop_duplicates(
            subset=["driver_id"],
            keep="last",
        )

        [
            [
                "driver_id",
                "driver_name",
                "constructor_id",
                "constructor_name",
            ]
        ]

        .rename(columns={

            "constructor_id":
                "last_known_constructor_id",

            "constructor_name":
                "last_known_constructor_name",
        })

        .sort_values("driver_name")
    )

    return {

        "total": len(drivers),

        "drivers":
            drivers.to_dict(orient="records"),
    }


# --------------------------------------------------
# 8. CONSTRUCTORS ENDPOINT
# --------------------------------------------------

@router.get("/constructors")
def constructors_v2():

    df = get_historical_dataframe()

    constructors = (

        df.drop_duplicates(
            subset=["constructor_id"],
            keep="last",
        )

        [
            [
                "constructor_id",
                "constructor_name",
            ]
        ]

        .sort_values("constructor_name")
    )

    return {

        "total": len(constructors),

        "constructors":
            constructors.to_dict(
                orient="records"
            ),
    }


# --------------------------------------------------
# 9. CIRCUITS ENDPOINT
# --------------------------------------------------

@router.get("/circuits")
def circuits_v2():

    df = get_historical_dataframe()

    circuits = (

        df.drop_duplicates(
            subset=["circuit_id"],
            keep="last",
        )

        [
            [
                "circuit_id",
                "circuit_name",
                "country",
            ]
        ]

        .sort_values("circuit_name")
    )

    return {

        "total": len(circuits),

        "circuits":
            circuits.to_dict(
                orient="records"
            ),
    }


# --------------------------------------------------
# 10. RACE PREDICTION ENDPOINT
# --------------------------------------------------

@router.post("/predict-race")
def predict_race_v2(
    request: RacePredictionRequestV2,
):

    engine = get_prediction_engine()

    participants = []

    for participant in request.participants:

        record = participant.model_dump()

        if not record["driver_name"]:

            record["driver_name"] = (
                record["driver_id"]
            )

        participants.append(record)

    try:

        return engine.predict_race(

            participants=participants,

            season=request.season,

            round_number=request.round_number,

            circuit_id=request.circuit_id,

            hypothetical=request.hypothetical,

            full_field_confirmed=(
                request.full_field_confirmed
            ),
        )

    except ValueError as error:

        raise HTTPException(

            status_code=400,

            detail=str(error),

        ) from error
