# RetainIQ: Customer Churn Prediction

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Predicts which telecom customers are likely to leave, explains why, and helps decide who is worth a retention offer. Served as a FastAPI service and a Streamlit dashboard.

**Stack:** Python, scikit-learn, XGBoost, Optuna, SHAP, FastAPI, Streamlit, MLflow, Docker, GitHub Actions

![Overview](docs/overview.png)

## Features
| Dashboard page | What it does |
|---|---|
| Overview | Churn rate and revenue lost, by tenure, contract, internet type and payment method |
| Check a customer | Risk score, SHAP reasons, what-if retention options, downloadable summary |
| Priority list | Bulk CSV scoring, ranked by expected revenue at risk |
| Profit simulator | Picks a contact threshold from offer cost, success rate and customer value |
| Model insights | Model comparison, global SHAP importance, calibration curve |
| Data drift | Population Stability Index between training data and new data |

![Customer check](docs/customer.png)

## Results
Data: IBM Telco Customer Churn, 7,043 customers, 26.5% churn. 80/20 stratified split.

| Model | 5-fold CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Logistic Regression | 0.846 | 0.842 |
| Random Forest | 0.846 | 0.843 |
| **XGBoost, Optuna-tuned (served)** | **0.850** | **0.848** |

At the F1-optimal threshold (0.32) the model catches **75% of churners** at 54% precision, compared with 52% of churners at a 0.5 threshold. The riskiest 20% of customers contain 51% of all churners. Figures can differ slightly between machines.

- **Tuning:** 30 Optuna trials gave almost no gain over the starting settings.
- **Calibration:** Brier scores with and without recalibration were nearly identical, so none is applied.

## Quick start
Tested with Python 3.13. On macOS, XGBoost also needs `brew install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m src.train                  # tune, train, save the model
streamlit run streamlit_app.py       # dashboard: http://localhost:8501
```

Other commands:
```bash
uvicorn app.main:app                 # API docs: http://localhost:8000/docs
python -m pytest                     # run after training
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The Docker image serves the API (not the dashboard) and trains the model during the build:
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, model name and threshold |
| POST | `/predict` | Score one customer, with top SHAP drivers |
| POST | `/predict/batch` | Score up to 1,000 customers |

`impact` in the response is a SHAP value in log-odds, not a percentage.

## Project structure
```
app/main.py          FastAPI service and input validation
src/train.py         Tuning, training, evaluation, MLflow logging
src/analytics.py     SHAP, profit curve, drift
src/ui.py            Dashboard styling
streamlit_app.py     Dashboard pages
tests/               API and analytics tests
data/                Dataset and its licence
```

## Design decisions
- Preprocessing is inside the scikit-learn pipeline, which prevents leakage and train/serve skew.
- Model and thresholds are chosen on training data only. The test set is used for reporting.
- Random Forest is a benchmark only, because served models need exact SHAP explanations here.
- SHAP values come from XGBoost's built-in TreeSHAP.

## Limitations
- One static snapshot of a public dataset.
- SHAP values and what-if options describe the model, not proven causes.
- Profit figures depend on assumed offer costs and success rates.
- Drift checks are manual; there is no authentication or automatic retraining.

## Data
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), Apache 2.0 (see `data/LICENSE`).

## License
Code is MIT licensed (see `LICENSE`). Datasets and sample images keep their own licences, listed above.
