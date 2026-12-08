"""Train and compare 3 churn models, track them in MLflow, save the best one."""
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data():
    df = pd.read_csv(ROOT / "data" / "Telco-Customer-Churn.csv")
    # 11 brand-new customers (tenure 0) have a blank TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = (df.pop("Churn") == "Yes").astype(int)
    return df.drop(columns="customerID"), y


def build_models(categorical):
    models = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=5,
            random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=SEED),
    }
    # Preprocessing lives inside the pipeline: no leakage, no train/serve skew
    return {
        name: Pipeline([
            ("prep", ColumnTransformer([
                ("num", StandardScaler(), NUMERIC),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ])),
            ("model", model),
        ])
        for name, model in models.items()
    }


def tune_xgboost(pipe, X, y, trials=30):
    """Search XGBoost settings with Optuna, using training data only."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # different folds from the final comparison, to limit optimistic bias
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)

    def objective(trial):
        pipe.set_params(
            model__n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
            model__max_depth=trial.suggest_int("max_depth", 2, 5),
            model__learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            model__subsample=trial.suggest_float("subsample", 0.6, 1.0),
            model__colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            model__min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            model__reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True))
        return cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    pipe.set_params(**{f"model__{k}": v for k, v in study.best_params.items()})
    return study.best_params


def main():
    X, y = load_data()
    categorical = [c for c in X.columns if c not in NUMERIC]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("telco-churn")

    models, results = build_models(categorical), {}
    best_params = tune_xgboost(models["xgboost"], X_train, y_train)
    for name, pipe in models.items():
        with mlflow.start_run(run_name=name):
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
            results[name] = {"cv_roc_auc": float(scores.mean()),
                             "cv_std": float(scores.std())}
            pipe.fit(X_train, y_train)
            results[name]["test_roc_auc"] = float(
                roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
            mlflow.log_params(pipe.named_steps["model"].get_params())
            mlflow.log_metrics(results[name])

    # Model and threshold are chosen on training data only; test stays unseen.
    # Only models with exact SHAP explanations are eligible to be served.
    best = max(("logistic_regression", "xgboost"), key=lambda n: results[n]["cv_roc_auc"])
    pipe = models[best]

    def out_of_fold(estimator):
        return cross_val_predict(estimator, X_train, y_train, cv=cv,
                                 method="predict_proba")[:, 1]

    oof = out_of_fold(pipe)
    # Calibration check: would recalibrating give better probabilities?
    brier = {"as_trained": float(brier_score_loss(y_train, oof))}
    for method in ("sigmoid", "isotonic"):
        calibrated = CalibratedClassifierCV(pipe, method=method, cv=5)
        brier[method] = float(brier_score_loss(y_train, out_of_fold(calibrated)))
    grid = np.arange(0.10, 0.71, 0.01)
    threshold = float(max(grid, key=lambda t: f1_score(y_train, oof >= t)))
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    top = np.argsort(proba)[::-1][: int(0.2 * len(proba))]
    final = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "recall_at_0.5": recall_score(y_test, proba >= 0.5),
        "churners_in_top_20pct": y_test.to_numpy()[top].sum() / y_test.sum(),
    }
    final = {k: round(float(v), 4) for k, v in final.items()}

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    Z = pipe.named_steps["prep"].transform(X_train)
    joblib.dump({"pipeline": pipe, "threshold": threshold, "model_name": best,
                 "z_mean": np.asarray(Z).mean(axis=0),
                 # used by the profit simulator to pick a threshold without the test set
                 "oof": {"probability": oof, "actual": y_train.to_numpy(),
                         "monthly": X_train["MonthlyCharges"].to_numpy()}},
                out / "model.joblib")
    observed, predicted = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    report = {"best_model": best, "threshold": round(threshold, 2),
              "rows": len(X), "churn_rate": round(float(y.mean()), 4),
              "comparison": results, "test_metrics": final,
              "xgboost_params": best_params,
              "calibration": {"cv_brier": brier,
                              "test_brier": float(brier_score_loss(y_test, proba)),
                              "predicted": predicted.tolist(),
                              "observed": observed.tolist()}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
