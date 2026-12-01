# All-Time-Series-Models-With-App
All Time-Series Models and Apps is an all-in-one workspace designed for seamless time-series analysis and forecasting. 


# 📊 Complete Time Series Models & Forecasting App (Streamlit)

An interactive Streamlit application for time series exploration, stationarity testing, model validation, and multi-step forecasting across **AR**, **MA**, **ARMA**, **ARIMA**, and **SARIMA** models. It supports loading data from a default sample dataset, a direct CSV URL/link, or a local CSV file upload.

---

## ✨ Key Features

- **Flexible Data Sources:**
  - **Default Sample:** Loads the monthly airline passengers dataset (`Month` and `Passengers`).
  - **CSV Link (URL):** Paste a direct `.csv` URL (such as a raw GitHub CSV link) with `@st.cache_data` caching.
  - **Upload CSV File:** Upload a local `.csv` file and choose the **Date Column** and **Target Value Column** in the sidebar.
- **Stationarity & Diagnostics:**
  - Runs the **Augmented Dickey-Fuller (ADF)** test (`ADF Statistic` and `p-value`) to check stationarity.
  - Provides an expandable view of the differenced series along with **ACF** and **PACF** plots.
- **Time Series Models Included:**
  - **AR** (`AutoReg`)
  - **MA** (Moving Average via `ARIMA(0, 0, q)` or differenced series reconstruction)
  - **ARMA** (`ARIMA(p, 0, q)`)
  - **ARIMA** (`ARIMA(p, d, q)`)
  - **SARIMA** (`SARIMAX` with seasonal order `(P, D, Q, s)`)
- **Validation & Forecasting:**
  - Splits data into train and test sets using a configurable **Test Split Ratio**.
  - Ranks models by **Test RMSE** and reports **Test MAE** in a validation leaderboard.
  - Plots historical train/test data alongside future forecasts and displays a forecast table (plus a detailed model summary when a single model is selected).

---

## 📁 Project Structure

```text
time-series-forecasting-app/
├── all_ts_models_app.py    # Single-file Streamlit time series app
├── series.py               # Starter time series script (ADF test & ARIMA exploration)
├── requirements.txt        # Python dependencies
├── .gitignore              # Ignores cache, virtual environments, and temp files
└── README.md               # Project documentation
