"""RetainIQ: web interface. Run: python -m streamlit run streamlit_app.py"""
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from app import main as api
from src import ui
from src.analytics import contributions, drift_report, profit_curve
from src.train import SEED, load_data

st.set_page_config(page_title="RetainIQ", page_icon="💜", layout="wide")


@st.cache_resource(show_spinner="Training and tuning the model (about a minute)...")
def load_model(_version=2):
    if not api.MODEL_PATH.exists() or "oof" not in joblib.load(api.MODEL_PATH):
        from src.train import main as train
        train()
    return joblib.load(api.MODEL_PATH)


api.state.update(load_model())
ui.setup()

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has a partner",
    "Dependents": "Has dependents", "tenure": "Months as a customer",
    "PhoneService": "Phone service", "MultipleLines": "Multiple phone lines",
    "InternetService": "Internet type", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly bill", "TotalCharges": "Total paid so far",
}
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
BASE = {"gender": "Female", "senior": False, "partner": False, "dependents": False,
        "phone": True, "lines": False, "paperless": True}
EXAMPLES = {
    "risky": {**BASE, "tenure": 2, "contract": "Month-to-month", "internet": "Fiber optic",
              "payment": "Electronic check", "monthly": 95.5,
              **{a: a.startswith("Streaming") for a in ADDONS}},
    "loyal": {**BASE, "tenure": 70, "contract": "Two year", "internet": "DSL",
              "payment": "Credit card (automatic)", "monthly": 60.0,
              **{a: a in ("OnlineSecurity", "TechSupport") for a in ADDONS}},
}


def use_example(name):
    st.session_state.update(EXAMPLES[name])


def yes_no(flag):
    return "Yes" if flag else "No"




RISK = {"high": (ui.RED, "High risk · contact soon"),
        "medium": (ui.AMBER, "Medium risk · keep watch"),
        "low": (ui.TEAL, "Low risk · likely to stay")}


def level(p):
    return "high" if p >= 0.6 else "medium" if p >= api.state["threshold"] else "low"


@st.cache_data
def raw_data():
    df = pd.read_csv("data/Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["left"] = (df["Churn"] == "Yes").astype(int)
    return df


@st.cache_data
def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


@st.cache_data
def global_importance():
    table = contributions(load_model(), split()[1]).abs().mean()
    table = table.sort_values(ascending=False).head(10)
    return pd.DataFrame({"Factor": [LABELS[n] for n in table.index],
                         "Impact": table.to_numpy()})


def metrics_report():
    return json.loads((api.MODEL_PATH.parent / "metrics.json").read_text())


def load_customer():
    """Fill the form from a real record in the dataset."""
    chosen = st.session_state.lookup
    if not chosen:
        return
    r = raw_data().set_index("customerID").loc[chosen]
    st.session_state.update({
        "gender": r.gender, "senior": bool(r.SeniorCitizen), "partner": r.Partner == "Yes",
        "dependents": r.Dependents == "Yes", "tenure": int(r.tenure),
        "phone": r.PhoneService == "Yes", "lines": r.MultipleLines == "Yes",
        "paperless": r.PaperlessBilling == "Yes", "contract": r.Contract,
        "internet": r.InternetService, "payment": r.PaymentMethod,
        "monthly": float(r.MonthlyCharges), **{a: r[a] == "Yes" for a in ADDONS}})


def overview():
    ui.hero("CUSTOMER RETENTION INTELLIGENCE", "Keep the customers you already have",
            "Spot who is likely to leave, understand why, and act where it pays off.")
    df = raw_data()
    lost = df[df.left == 1]
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(df):,}")
    b.metric("Churn rate", f"{df.left.mean():.1%}")
    c.metric("Customers lost", f"{len(lost):,}")
    d.metric("Monthly revenue lost", f"{lost.MonthlyCharges.sum():,.0f}")

    left, right = st.columns([3, 2])
    with left, ui.card("tenure", "Churn rate by months as a customer"):
        trend = df[df.tenure > 0].groupby("tenure", as_index=False).left.mean()
        ui.show(alt.Chart(trend).mark_area(
            color=ui.VIOLET, opacity=0.35, line={"color": ui.VIOLET, "strokeWidth": 2.5},
            interpolate="monotone").encode(
            x=alt.X("tenure:Q", title="months"),
            y=alt.Y("left:Q", title=None, axis=alt.Axis(format="%")),
            tooltip=["tenure", alt.Tooltip("left:Q", format=".0%")]))
    with right, ui.card("contract", "Churn rate by contract"):
        ui.bars(df.groupby("Contract", as_index=False).left.mean(), "left", "Contract",
                color=ui.TEAL, height=240)
    left, right = st.columns(2)
    for column, field, title in ((left, "InternetService", "By internet type"),
                                 (right, "PaymentMethod", "By payment method")):
        with column, ui.card(field, title):
            rate = df.groupby(field, as_index=False).left.mean()
            ui.bars(rate.sort_values("left", ascending=False), "left", field, height=180)


def predict_page():
    for key, value in EXAMPLES["risky"].items():
        st.session_state.setdefault(key, value)
    ui.hero("SINGLE CUSTOMER", "Check a customer",
            "Change any detail and the score, reasons and actions update instantly.")
    st.selectbox("Load a real customer from the dataset", raw_data().customerID,
                 index=None, placeholder="Search by customer ID", key="lookup",
                 on_change=load_customer)
    left, right = st.columns([3, 2], gap="large")
    with left:
        a, b = st.columns(2)
        a.button("Try a risky customer", on_click=use_example, args=("risky",),
                 width="stretch")
        b.button("Try a loyal customer", on_click=use_example, args=("loyal",),
                 width="stretch")

        with ui.card("account", "Account"):
            a, b = st.columns(2)
            tenure = a.slider("Months as a customer", 0, 72, key="tenure")
            monthly = b.slider("Monthly bill", 18.0, 120.0, step=0.5, key="monthly")
            contract = a.selectbox("Contract", ["Month-to-month", "One year", "Two year"],
                                   key="contract")
            payment = b.selectbox("Payment method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)",
                "Credit card (automatic)"], key="payment")
            paperless = a.checkbox("Paperless billing", key="paperless")

        with ui.card("services", "Services"):
            a, b = st.columns(2)
            internet = a.selectbox("Internet type", ["DSL", "Fiber optic", "No"], key="internet",
                                   format_func=lambda v: "No internet" if v == "No" else v)
            phone = b.checkbox("Phone service", key="phone")
            lines = b.checkbox("Multiple phone lines", key="lines", disabled=not phone)
            cols = st.columns(3)
            addons = {name: cols[i % 3].checkbox(LABELS[name], key=name,
                                                 disabled=internet == "No")
                      for i, name in enumerate(ADDONS)}

        with st.expander("About the customer"):
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True, key="gender")
            senior = st.checkbox("Senior citizen", key="senior")
            partner = st.checkbox("Has a partner", key="partner")
            dependents = st.checkbox("Has dependents", key="dependents")

    customer = {
        "gender": gender, "SeniorCitizen": int(senior), "Partner": yes_no(partner),
        "Dependents": yes_no(dependents), "tenure": tenure, "PhoneService": yes_no(phone),
        "MultipleLines": yes_no(lines) if phone else "No phone service",
        "InternetService": internet,
        **{n: yes_no(v) if internet != "No" else "No internet service"
           for n, v in addons.items()},
        "Contract": contract, "PaperlessBilling": yes_no(paperless),
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": round(tenure * monthly, 2),  # estimate
    }
    probability = api.score([customer])[0]
    values = contributions(api.state, pd.DataFrame([customer])).iloc[0]
    ranked = values[values.abs().sort_values(ascending=False).index].head(6)
    items = [(f"{LABELS[n]}: <b>{customer[n]}</b>", float(v)) for n, v in ranked.items()]

    with right:
        color, label = RISK[level(probability)]
        with ui.card("score"):
            ui.dial(probability, color, label)
        with ui.card("why", "Why this score (SHAP)"):
            ui.reasons(items)
        ideas = retention(customer, probability)
        report = [f"Churn risk: {probability:.0%} ({level(probability)})", "", "Main factors:"]
        report += [f"- {LABELS[n]} = {customer[n]} ({'raises' if v > 0 else 'lowers'} risk)"
                   for n, v in ranked.items()]
        if ideas:
            report += ["", "Options the model scores lower:"]
            report += [f"- {name}: {p:.0%}" for p, name in ideas]
        st.download_button("Download customer summary", "\n".join(report),
                           "customer_summary.txt", width="stretch")
        st.caption("Patterns the model found, not proven causes. "
                   "Total paid is estimated as months × monthly bill.")


def retention(customer, probability):
    """Re-score the customer with one change at a time."""
    options = {}
    if customer["Contract"] == "Month-to-month":
        options["Move to a one-year contract"] = {"Contract": "One year"}
        options["Move to a two-year contract"] = {"Contract": "Two year"}
    for field in ("TechSupport", "OnlineSecurity"):
        if customer[field] == "No":
            options[f"Add {LABELS[field].lower()}"] = {field: "Yes"}
    if customer["PaymentMethod"] == "Electronic check":
        options["Switch to automatic card payment"] = {
            "PaymentMethod": "Credit card (automatic)"}
    if not options:
        return []
    scores = api.score([{**customer, **change} for change in options.values()])
    better = sorted((p, n) for n, p in zip(options, scores) if p < probability - 0.005)[:4]
    if better:
        with ui.card("keep", "What could keep them"):
            for p, name in better:
                st.markdown(f"{name}  \n{probability:.0%} → :green[**{p:.0%}**]")
    return better


def bulk_page():
    ui.hero("PRIORITY LIST", "Score many customers",
            "Ranked by revenue at risk, so your team calls the most valuable first.")
    sample = raw_data().sample(200, random_state=1).drop(columns=["Churn", "left"])
    a, b = st.columns([2, 1])
    upload = a.file_uploader("Upload a CSV (up to 1,000 rows)", type="csv")
    demo = b.toggle("Use 200 sample customers")
    b.download_button("Download sample CSV", sample.to_csv(index=False),
                      "sample_customers.csv", "text/csv")
    if not upload and not demo:
        st.info("Upload a file or switch on the sample customers.")
        return
    try:
        data = pd.read_csv(upload) if upload else sample.copy()
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
        batch = api.Batch(customers=data[list(api.Customer.model_fields)].to_dict("records"))
    except (KeyError, ValueError, ValidationError) as error:
        st.error(f"This file doesn't match the expected format.\n\n{error}")
        return
    rows = pd.DataFrame([c.model_dump() for c in batch.customers])
    proba = np.array(api.score(rows.to_dict("records")))
    main_reason = contributions(api.state, rows).idxmax(axis=1).map(LABELS)
    data.insert(0, "Risk", proba)
    data.insert(1, "Revenue at risk", proba * data.MonthlyCharges.to_numpy())
    data.insert(2, "Level", [level(p).title() for p in proba])
    data.insert(3, "Main reason", main_reason.to_numpy())
    data = data.sort_values("Revenue at risk", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Customers checked", len(data))
    b.metric("At risk", int((proba >= api.state["threshold"]).sum()))
    c.metric("Expected monthly revenue at risk", f"{data['Revenue at risk'].sum():,.0f}")
    levels = st.pills("Show", ["High", "Medium", "Low"], selection_mode="multi",
                      default=["High", "Medium", "Low"])
    shown = data[data.Level.isin(levels)]
    st.dataframe(shown, hide_index=True, column_config={
        "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1,
                                                format="percent"),
        "Revenue at risk": st.column_config.NumberColumn(format="%.0f")})
    st.download_button("Download results", shown.to_csv(index=False),
                       "churn_results.csv", "text/csv", type="primary")


def profit_page():
    ui.hero("BUSINESS VALUE", "Profit simulator",
            "Who is worth a retention offer? Set your costs and see the best cut-off.")
    with ui.card("inputs", "Your assumptions"):
        a, b, c = st.columns(3)
        cost = a.slider("Cost of one offer", 5, 200, 50, 5)
        success = b.slider("Churners the offer saves (%)", 5, 80, 30, 5) / 100
        months = c.slider("Months of billing kept", 3, 36, 12, 1)

    # choose the cut-off on training predictions, then report it on unseen customers
    oof = api.state["oof"]
    train_curve = profit_curve(oof["probability"], oof["actual"], oof["monthly"],
                               cost, success, months)
    best = float(train_curve.loc[train_curve.profit.idxmax(), "threshold"])
    _, X_test, _, y_test = split()
    curve = profit_curve(api.state["pipeline"].predict_proba(X_test)[:, 1], y_test,
                         X_test.MonthlyCharges, cost, success, months)
    row = curve[np.isclose(curve.threshold, best)].iloc[0]
    everyone = float((y_test * success * X_test.MonthlyCharges * months - cost).sum())

    a, b, c, d = st.columns(4)
    a.metric("Best cut-off", f"{best:.0%}")
    b.metric("Customers to contact", f"{int(row.contacted):,}")
    c.metric("Net gain", f"{row.profit:,.0f}")
    d.metric("Gain if you contact everyone", f"{everyone:,.0f}")
    with ui.card("curve", f"Net gain at each cut-off ({len(y_test):,} unseen customers)"):
        line = alt.Chart(curve).mark_line(color=ui.TEAL, strokeWidth=3).encode(
            x=alt.X("threshold:Q", title="contact customers with risk above",
                    axis=alt.Axis(format="%")),
            y=alt.Y("profit:Q", title=None),
            tooltip=[alt.Tooltip("threshold:Q", format=".0%"), "profit", "contacted"])
        rule = alt.Chart(pd.DataFrame({"t": [best]})).mark_rule(
            color=ui.AMBER, strokeDash=[6, 4]).encode(x="t:Q")
        ui.show(line + rule, 300)
        st.caption("The success rate and months kept are your assumptions, not model "
                   "outputs. Test them with a real campaign before relying on the figure.")


def insights():
    ui.hero("UNDER THE HOOD", "Model insights",
            "What drives predictions, and how far you can trust them.")
    report = metrics_report()
    m = report["test_metrics"]
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{m['roc_auc']:.2f}")
    b.metric("Leavers caught", f"{m['recall']:.0%}")
    c.metric("Correct alerts", f"{m['precision']:.0%}")
    d.metric("Leavers in riskiest 20%", f"{m['churners_in_top_20pct']:.0%}")
    left, right = st.columns(2)
    with left, ui.card("global", "What matters most (average SHAP impact)"):
        ui.bars(global_importance(), "Impact", "Factor", fmt=".2f", height=300)
    with right, ui.card("calibration", "Calibration: predicted vs actual"):
        cal = report["calibration"]
        points = pd.DataFrame({"predicted": cal["predicted"], "observed": cal["observed"]})
        axis = alt.Axis(format="%")
        ideal = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(
            color=ui.MUTED, strokeDash=[5, 5]).encode(x="x:Q", y="x:Q")
        actual = alt.Chart(points).mark_line(color=ui.TEAL, point=True).encode(
            x=alt.X("predicted:Q", title="predicted risk", axis=axis),
            y=alt.Y("observed:Q", title="share who left", axis=axis),
            tooltip=[alt.Tooltip("predicted:Q", format=".0%"),
                     alt.Tooltip("observed:Q", format=".0%")])
        ui.show(ideal + actual, 264)
        st.caption(f"Closer to the dashed line is better. Brier score "
                   f"{cal['test_brier']:.3f}.")
    with ui.card("models", "Models compared (test ROC-AUC)"):
        names = {"logistic_regression": "Logistic Regression",
                 "random_forest": "Random Forest", "xgboost": "XGBoost (Optuna-tuned)"}
        table = pd.DataFrame([{"Model": names[k], "AUC": v["test_roc_auc"]}
                              for k, v in report["comparison"].items()])
        ui.bars(table, "AUC", "Model", fmt=".3f", height=140)


def drift_page():
    ui.hero("MONITORING", "Data drift",
            "Check whether new customers still look like the ones the model learned from.")
    reference, X_test = split()[0], split()[1]
    upload = st.file_uploader("Upload recent customer data (CSV)", type="csv")
    simulate = st.toggle("Simulate a price rise and more month-to-month contracts")
    if upload:
        try:
            current = pd.read_csv(upload)[list(reference.columns)]
            for column in ("tenure", "MonthlyCharges", "TotalCharges"):
                current[column] = pd.to_numeric(current[column], errors="coerce").fillna(0)
        except (KeyError, ValueError) as error:
            st.error(f"This file doesn't match the expected columns: {error}")
            return
        if len(current) < 200:
            st.warning("Under 200 rows: small samples can look drifted by chance.")
    else:
        current = X_test.copy()
        st.caption("Showing held-out customers. Upload a file to check your own.")
    if simulate:
        current["MonthlyCharges"] *= 1.25
        current.loc[current.sample(frac=0.5, random_state=1).index,
                    "Contract"] = "Month-to-month"
    table = drift_report(reference, current)
    drifted = int((table.status == "Drifted").sum())
    a, b, c = st.columns(3)
    a.metric("Drifted fields", drifted)
    b.metric("Fields to watch", int((table.status == "Watch").sum()))
    c.metric("Stable fields", int((table.status == "Stable").sum()))
    if drifted:
        st.error("The data has shifted. Check the model's accuracy and consider retraining.")
    else:
        st.success("No major shift detected.")
    table["Field"] = table.feature.map(LABELS)
    with ui.card("psi", "Population Stability Index (0.25 or more means drifted)"):
        ui.show(alt.Chart(table.head(10)).mark_bar(cornerRadiusEnd=7).encode(
            x=alt.X("psi:Q", title=None), y=alt.Y("Field:N", sort=None, title=None),
            color=alt.Color("status:N", title=None, scale=alt.Scale(
                domain=["Stable", "Watch", "Drifted"], range=[ui.TEAL, ui.AMBER, ui.RED])),
            tooltip=["Field", alt.Tooltip("psi:Q", format=".3f"), "status"]), 300)


nav = st.navigation([
    st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(predict_page, title="Check a customer", icon=":material/person_search:",
            url_path="customer"),
    st.Page(bulk_page, title="Priority list", icon=":material/group:", url_path="bulk"),
    st.Page(profit_page, title="Profit simulator", icon=":material/savings:",
            url_path="profit"),
    st.Page(insights, title="Model insights", icon=":material/insights:", url_path="insights"),
    st.Page(drift_page, title="Data drift", icon=":material/monitoring:", url_path="drift"),
])
st.sidebar.markdown("### 💜 RetainIQ")
st.sidebar.caption("XGBoost · SHAP · Optuna")
# keep form values when switching pages
for key in EXAMPLES["risky"]:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
nav.run()
