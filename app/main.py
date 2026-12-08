"""FastAPI service that scores customers for churn risk."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.analytics import contributions

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
YesNo = Literal["Yes", "No"]
Internet = Literal["Yes", "No", "No internet service"]
state: dict = {}


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No",
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5,
        "TotalCharges": 191.0}})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Internet
    OnlineBackup: Internet
    DeviceProtection: Internet
    TechSupport: Internet
    StreamingTV: Internet
    StreamingMovies: Internet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Driver(BaseModel):
    feature: str
    value: str
    impact: float


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_level: Literal["low", "medium", "high"]
    top_drivers: list[Driver]


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.update(joblib.load(MODEL_PATH))
    yield
    state.clear()


app = FastAPI(title="Customer Churn Prediction API", version="2.0.0", lifespan=lifespan)


def score(rows: list[dict]) -> list[float]:
    return state["pipeline"].predict_proba(pd.DataFrame(rows))[:, 1].tolist()


def drivers(rows: list[dict]) -> list[list[Driver]]:
    """Top SHAP contributions that push each customer's risk up (log-odds)."""
    table = contributions(state, pd.DataFrame(rows))
    return [[Driver(feature=n, value=str(row[n]), impact=round(float(v), 4))
             for n, v in values.sort_values(ascending=False).head(3).items() if v > 0]
            for row, (_, values) in zip(rows, table.iterrows())]


def build(p: float, top: list[Driver]) -> Prediction:
    threshold = state["threshold"]
    risk = "high" if p >= 0.6 else "medium" if p >= threshold else "low"
    return Prediction(churn_probability=round(p, 4), will_churn=p >= threshold,
                      risk_level=risk, top_drivers=top)


@app.get("/health")
def health():
    return {"status": "ok", "model": state["model_name"],
            "threshold": round(state["threshold"], 2)}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    row = customer.model_dump()
    return build(score([row])[0], drivers([row])[0])


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch):
    rows = [c.model_dump() for c in batch.customers]
    return [build(p, d) for p, d in zip(score(rows), drivers(rows))]
