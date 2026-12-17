import os
import pickle
from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="PJM Electricity Demand Forecast", page_icon="⚡", layout="wide")

TARGET = "PJM_MW (Electricity Demand)"
EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
MODEL_PATH = "xgb_model.pkl"

# same order LabelEncoder produced in the notebook (alphabetical)
WEEKDAY_CODE = {"Friday": 0, "Monday": 1, "Saturday": 2, "Sunday": 3,
                "Thursday": 4, "Tuesday": 5, "Wednesday": 6}
SEASON_CODE = {"Fall": 0, "Spring": 1, "Summer": 2, "Winter": 3}
FEATURES = ["hour", "dayofweek", "weekday", "quarter", "month", "year", "dayofyear",
            "dayofmonth", "weekofyear", "date_offset", "season"]


# ---------- features (identical to the notebook) ----------
def create_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.Series(idx, index=idx)
    df = pd.DataFrame(index=idx)
    df["hour"] = d.dt.hour
    df["dayofweek"] = d.dt.dayofweek
    df["weekday"] = d.dt.day_name().map(WEEKDAY_CODE)
    df["quarter"] = d.dt.quarter
    df["month"] = d.dt.month
    df["year"] = d.dt.year
    df["dayofyear"] = d.dt.dayofyear
    df["dayofmonth"] = d.dt.day
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["date_offset"] = (d.dt.month * 100 + d.dt.day - 320) % 1300
    season = pd.cut(df["date_offset"], bins=[0, 300, 602, 900, 1300],
                    labels=["Spring", "Summer", "Fall", "Winter"],
                    right=False, include_lowest=True)
    df["season"] = season.astype(str).map(SEASON_CODE)
    return df[FEATURES]


# ---------- real-time data from the EIA API ----------
def get_api_key():
    try:
        if "EIA_API_KEY" in st.secrets:
            return st.secrets["EIA_API_KEY"]
    except Exception:
        pass
    return os.environ.get("EIA_API_KEY", "")


@st.cache_data(ttl=3600, show_spinner=False)  # refresh every hour
def fetch_eia(api_key: str, start: str, end: str, max_rows: int = 20000) -> pd.DataFrame:
    params = {
        "frequency": "hourly", "data[0]": "value",
        "facets[respondent][0]": "PJM", "facets[type][0]": "D",
        "start": start, "end": end,
        "sort[0][column]": "period", "sort[0][direction]": "asc",
        "api_key": api_key, "offset": 0, "length": 5000,
    }
    rows = []
    while len(rows) < max_rows:
        r = requests.get(EIA_URL, params=params, timeout=30)
        r.raise_for_status()
        batch = r.json().get("response", {}).get("data", [])
        if not batch:
            break
        rows.extend(batch)
        params["offset"] += 5000
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Datetime"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H")
    df[TARGET] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("Datetime")[[TARGET]].dropna().sort_index()


# ---------- model ----------
@st.cache_resource(show_spinner="Loading model...")
def load_model(api_key: str):
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f), "Loaded trained model (xgb_model.pkl)"
    # fallback: train from the API so the app still works without the pickle
    from xgboost import XGBRegressor
    df = fetch_eia(api_key, "2019-01-01T00", datetime.utcnow().strftime("%Y-%m-%dT%H"), 80000)
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[(df[TARGET] >= q1 - 1.5 * iqr) & (df[TARGET] <= q3 + 1.5 * iqr)]
    m = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
    m.fit(create_features(df.index), df[TARGET])
    return m, "xgb_model.pkl not found: model trained from EIA data"


def predict(model, idx):
    X = create_features(idx)
    cols = list(getattr(model, "feature_names_in_", FEATURES))
    return model.predict(X[cols])


# ---------- UI ----------
st.title("⚡ PJM Electricity Demand Forecast")
st.caption("XGBoost model + live data from the U.S. EIA API")

api_key = get_api_key() or st.sidebar.text_input("EIA API key", type="password")
if not api_key:
    st.info("Add your EIA API key in the sidebar (or in Streamlit secrets as EIA_API_KEY).")
    st.stop()

model, msg = load_model(api_key)
st.sidebar.success(msg)

tab1, tab2, tab3 = st.tabs(["📡 Live data vs model", "📈 Forecast", "🎯 Single prediction"])

with tab1:
    days = st.slider("Days of recent data", 2, 30, 7)
    try:
        end = datetime.utcnow()
        live = fetch_eia(api_key, (end - timedelta(days=days)).strftime("%Y-%m-%dT00"),
                         end.strftime("%Y-%m-%dT%H"))
    except Exception as e:
        st.error(f"Could not fetch data from EIA: {e}")
        live = pd.DataFrame()
    if live.empty:
        st.warning("No data returned.")
    else:
        live["Predicted"] = predict(model, live.index)
        mape = ((live[TARGET] - live["Predicted"]).abs() / live[TARGET]).mean() * 100
        mae = (live[TARGET] - live["Predicted"]).abs().mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Latest actual (MW)", f"{live[TARGET].iloc[-1]:,.0f}")
        c2.metric("MAE (MW)", f"{mae:,.0f}")
        c3.metric("MAPE", f"{mape:.1f}%")
        fig = go.Figure()
        fig.add_scatter(x=live.index, y=live[TARGET], name="Actual (EIA live)")
        fig.add_scatter(x=live.index, y=live["Predicted"], name="Model prediction")
        fig.update_layout(xaxis_title="Datetime", yaxis_title="MW", height=450)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Last data point: {live.index[-1]} (EIA data is usually delayed by several hours)")

with tab2:
    c1, c2 = st.columns(2)
    start_d = c1.date_input("From", datetime.utcnow().date())
    horizon = c2.slider("Horizon (days)", 1, 60, 7)
    idx = pd.date_range(pd.Timestamp(start_d), periods=horizon * 24, freq="h")
    fc = pd.DataFrame({"Forecast (MW)": predict(model, idx)}, index=idx)
    fig = go.Figure(go.Scatter(x=fc.index, y=fc["Forecast (MW)"], name="Forecast"))
    fig.update_layout(xaxis_title="Datetime", yaxis_title="MW", height=450)
    st.plotly_chart(fig, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Peak (MW)", f"{fc.iloc[:, 0].max():,.0f}")
    c2.metric("Lowest (MW)", f"{fc.iloc[:, 0].min():,.0f}")
    c3.metric("Average (MW)", f"{fc.iloc[:, 0].mean():,.0f}")
    st.download_button("Download forecast (CSV)", fc.to_csv().encode(), "forecast.csv", "text/csv")

with tab3:
    c1, c2 = st.columns(2)
    d = c1.date_input("Date", datetime.utcnow().date(), key="single_d")
    h = c2.slider("Hour", 0, 23, 12)
    ts = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=h)])
    st.metric("Predicted demand", f"{predict(model, ts)[0]:,.0f} MW")
