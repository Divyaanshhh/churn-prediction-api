import joblib
import numpy as np
import pandas as pd

from app.main import MODEL_PATH
from src.analytics import contributions, drift_report, profit_curve
from src.train import load_data


def test_shap_values_add_up_to_the_prediction():
    bundle = joblib.load(MODEL_PATH)
    X = load_data()[0].head(20)
    p = bundle["pipeline"].predict_proba(X)[:, 1]
    margin = np.log(p / (1 - p))
    base = margin - contributions(bundle, X).sum(axis=1).to_numpy()
    assert np.allclose(base, base[0], atol=1e-3)  # same base value for everyone


def test_profit_curve():
    curve = profit_curve([0.9, 0.2], [1, 0], [100, 100], offer_cost=10,
                         success_rate=0.5, months_kept=10).set_index("threshold")
    assert curve.loc[0.5, "profit"] == 490
    assert curve.loc[0.1, "profit"] == 480


def test_drift_detects_shift():
    X = load_data()[0]
    assert (drift_report(X, X).status == "Stable").all()
    shifted = X.assign(MonthlyCharges=X.MonthlyCharges * 1.5)
    report = drift_report(X, shifted).set_index("feature")
    assert report.loc["MonthlyCharges", "status"] == "Drifted"
