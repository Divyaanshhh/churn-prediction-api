"""Explanations, business value and drift checks shared by the API and the app."""
import numpy as np
import pandas as pd
import xgboost as xgb


def contributions(bundle, rows: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-odds) per original column, one row per customer.

    XGBoost computes exact TreeSHAP natively. For a linear model, SHAP is
    coefficient x (value - training average).
    """
    pipe = bundle["pipeline"]
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Z = np.asarray(prep.transform(rows))
    if hasattr(model, "get_booster"):
        values = model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
    else:
        values = model.coef_[0] * (Z - bundle["z_mean"])
    # add the one-hot columns back together: "cat__Contract_One year" -> "Contract"
    names = [n.split("__")[1].split("_")[0] for n in prep.get_feature_names_out()]
    return pd.DataFrame(values, columns=names, index=rows.index).T.groupby(level=0).sum().T


def profit_curve(probability, actual, monthly, offer_cost, success_rate, months_kept):
    """Net gain of contacting everyone above each threshold.

    A contacted churner stays with `success_rate` probability and is then worth
    `months_kept` monthly bills. Every contact costs `offer_cost`.
    """
    probability, actual, monthly = map(np.asarray, (probability, actual, monthly))
    gain = actual * success_rate * monthly * months_kept - offer_cost
    rows = []
    for t in np.round(np.arange(0.05, 0.91, 0.01), 2):
        chosen = probability >= t
        rows.append({"threshold": float(t), "profit": float(gain[chosen].sum()),
                     "contacted": int(chosen.sum()),
                     "churners_reached": int(actual[chosen].sum())})
    return pd.DataFrame(rows)


def psi(reference: pd.Series, current: pd.Series) -> float:
    """Population Stability Index: how far `current` has moved from `reference`."""
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > 10:
        edges = np.unique(reference.quantile(np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    a = reference.value_counts(normalize=True)
    b = current.value_counts(normalize=True)
    keys = a.index.union(b.index)
    a = a.reindex(keys, fill_value=0).clip(lower=1e-4)
    b = b.reindex(keys, fill_value=0).clip(lower=1e-4)
    return float(((b - a) * np.log(b / a)).sum())


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(reference[c], current[c])} for c in reference]
    table = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    table["status"] = np.select([table.psi >= 0.25, table.psi >= 0.1],
                                ["Drifted", "Watch"], "Stable")
    return table
