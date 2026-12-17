# PJM Electricity Demand Forecast (Streamlit)

XGBoost model (calendar features) + live hourly data from the EIA API.

## Run locally
```
pip install -r requirements.txt
# put xgb_model.pkl (saved from the notebook) next to app.py
export EIA_API_KEY=your_key
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push `app.py`, `requirements.txt`, `xgb_model.pkl` to a GitHub repo.
2. share.streamlit.io -> New app -> choose repo / `app.py`.
3. Advanced settings -> Secrets: `EIA_API_KEY = "your_key"`.

## Real-time data
`fetch_eia()` calls the EIA v2 API (PJM, type D) for the last N days, pages through results
(5000 rows per request), and is cached for 1 hour (`st.cache_data(ttl=3600)`).
The live actuals are compared with the model's predictions (MAE / MAPE) on the first tab.
