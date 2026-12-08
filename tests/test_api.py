import pytest
from fastapi.testclient import TestClient

from app.main import Customer, app

HIGH_RISK = Customer.model_config["json_schema_extra"]["example"]
LOW_RISK = {**HIGH_RISK, "tenure": 70, "Contract": "Two year",
            "InternetService": "DSL", "OnlineSecurity": "Yes", "TechSupport": "Yes",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 60.0, "TotalCharges": 4200.0}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_risk_ordering(client):
    high = client.post("/predict", json=HIGH_RISK).json()
    low = client.post("/predict", json=LOW_RISK).json()
    assert high["churn_probability"] > low["churn_probability"]
    assert high["will_churn"] and not low["will_churn"]


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [HIGH_RISK, LOW_RISK]})
    assert r.status_code == 200 and len(r.json()) == 2


@pytest.mark.parametrize("bad", [{"tenure": -1}, {"Contract": "Weekly"}, {"extra": 1}])
def test_rejects_invalid_input(client, bad):
    assert client.post("/predict", json={**HIGH_RISK, **bad}).status_code == 422
