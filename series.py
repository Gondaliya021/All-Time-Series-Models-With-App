"""# Load libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error

# TIME - SERIES MODEL

# AR
# MA
# ARIMA <- IF SEASONAL DATA DON'T HAVE THEN USE THIS
# ARMA <- IF STATIONARY DATA HAVE THEN USE THIS 
# SARIMA 



# Load and prepare the dataset
data = pd.read_csv('https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv')
df = pd.DataFrame(data)
df.columns = ['Month', 'Passengers']
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

# Plot the data
df.plot(figsize=(12, 6))
plt.title('Monthly Airline Passenger Numbers 1949-1960')
plt.ylabel('Passengers')
plt.xlabel('Date')
plt.show()

from statsmodels.tsa.stattools import adfuller

result = adfuller(df['Passengers'])
print('ADF Statistic: %f' % result[0])
print('p-value: %f' % result[1]) 
# -> if p value is > 0.05 so fail to reject the null hypothesis and conclude that the time series is stationary.
# If p value is greater than 0.05 not stationary -> difference needed to make it 

df_diff = df.diff().dropna()
df_diff.plot()
plt.show()

from statsmodels.tsa.arima.model import ARIMA
model_ma = ARIMA(df_diff, order=(0, 0, 2), test_size=0.2)  # MA model
ma_model_fit = model_ma.fit()
print(ma_model_fit.summary())
"""
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="All Time Series Models App",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Complete Time Series Models & Forecasting App")
st.write(
    "Includes **AR**, **MA**, **ARMA**, **ARIMA**, and **SARIMA** with"
    " stationarity testing (ADF), validation scores, and future forecasting."
)

DEFAULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"


@st.cache_data(show_spinner=False)
def load_csv_from_source(source_key: str) -> pd.DataFrame:
  return pd.read_csv(source_key)


# --- 1. DATA LOADING ---
st.sidebar.header("1. Data Source")
source_mode = st.sidebar.radio(
    "Choose data source",
    ["Default Sample", "CSV Link (URL)", "Upload CSV File"],
    index=0,
)

raw_df = None

if source_mode == "Default Sample":
  try:
    raw_df = load_csv_from_source(DEFAULT_URL)
  except Exception as exc:
    st.error(f"Could not load default sample dataset: {exc}")
    st.stop()

elif source_mode == "CSV Link (URL)":
  csv_url = st.sidebar.text_input(
      "Paste CSV URL",
      value=DEFAULT_URL,
      placeholder="https://example.com/your_series.csv",
  )
  if not csv_url.strip():
    st.info("Enter a valid `.csv` URL in the sidebar to load data.")
    st.stop()
  try:
    raw_df = load_csv_from_source(csv_url.strip())
  except Exception as exc:
    st.error(f"Could not load CSV from link: {exc}")
    st.stop()

elif source_mode == "Upload CSV File":
  uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
  if uploaded_file is None:
    st.info("Upload a `.csv` file in the sidebar to continue.")
    st.stop()
  try:
    raw_df = pd.read_csv(uploaded_file)
  except Exception as exc:
    st.error(f"Could not read uploaded CSV file: {exc}")
    st.stop()

if raw_df is None or raw_df.empty or len(raw_df.columns) < 2:
  st.error(
      "The dataset must contain at least one Date/Time column and one numeric"
      " Target column."
  )
  st.stop()

date_col = st.sidebar.selectbox("Date Column", raw_df.columns, index=0)
numeric_candidates = [c for c in raw_df.columns if c != date_col]
target_col = st.sidebar.selectbox(
    "Target Value Column", numeric_candidates, index=0
)

df = raw_df[[date_col, target_col]].copy()
df.columns = ["Date", "Value"]
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
df = df.dropna().sort_values("Date").set_index("Date")

if len(df) < 15:
  st.error("Please provide a time series with at least 15 valid observations.")
  st.stop()

inferred_freq = pd.infer_freq(df.index)
working_freq = inferred_freq if inferred_freq else "MS"

# --- 2. MODEL & PARAMETER CONTROLS ---
st.sidebar.header("2. Validation & Forecast")
test_ratio = st.sidebar.slider(
    "Test Split Ratio", min_value=0.10, max_value=0.35, value=0.20, step=0.05
)
forecast_steps = st.sidebar.number_input(
    "Future Forecast Steps", min_value=1, max_value=48, value=12, step=1
)

st.sidebar.header("3. Model Orders")
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Compare All Models", "AR", "MA", "ARMA", "ARIMA", "SARIMA"],
    index=0,
)

st.sidebar.markdown("**Non-Seasonal Orders (p, d, q)**")
p = st.sidebar.number_input(
    "p (AR lag order)", min_value=0, max_value=12, value=2, step=1
)
d = st.sidebar.number_input(
    "d (Differencing order)", min_value=0, max_value=3, value=1, step=1
)
q = st.sidebar.number_input(
    "q (MA lag order)", min_value=0, max_value=12, value=2, step=1
)

st.sidebar.markdown("**Seasonal Orders for SARIMA (P, D, Q, s)**")
P = st.sidebar.number_input("P", min_value=0, max_value=4, value=1, step=1)
D = st.sidebar.number_input("D", min_value=0, max_value=2, value=1, step=1)
Q = st.sidebar.number_input("Q", min_value=0, max_value=4, value=1, step=1)
s = st.sidebar.number_input(
    "s (Seasonal period, e.g. 12)", min_value=2, max_value=24, value=12, step=1
)


def fit_and_forecast_single(
    model_name: str,
    series: pd.Series,
    steps: int,
    p_val: int,
    d_val: int,
    q_val: int,
    P_val: int,
    D_val: int,
    Q_val: int,
    s_val: int,
):
  """Fits a time-series model on `series` and returns a forecast array of length `steps`."""
  if model_name == "AR":
    ar_lags = max(1, int(p_val))
    fitted = AutoReg(series, lags=ar_lags).fit()
    pred = fitted.predict(start=len(series), end=len(series) + steps - 1)
    return np.asarray(pred, dtype=float), fitted

  if model_name == "MA":
    ma_q = max(1, int(q_val))
    if d_val > 0:
      diff_series = series.diff(int(d_val)).dropna()
      fitted = ARIMA(diff_series, order=(0, 0, ma_q)).fit()
      diff_fc = np.asarray(fitted.forecast(steps=steps), dtype=float)
      if int(d_val) == 1:
        reconstructed = series.iloc[-1] + np.cumsum(diff_fc)
      else:
        arima_ma = ARIMA(series, order=(0, int(d_val), ma_q)).fit()
        reconstructed = np.asarray(arima_ma.forecast(steps=steps), dtype=float)
      return reconstructed, fitted
    else:
      fitted = ARIMA(series, order=(0, 0, ma_q)).fit()
      pred = fitted.forecast(steps=steps)
      return np.asarray(pred, dtype=float), fitted

  if model_name == "ARMA":
    arma_p = max(1, int(p_val))
    arma_q = max(1, int(q_val))
    fitted = ARIMA(series, order=(arma_p, 0, arma_q)).fit()
    pred = fitted.forecast(steps=steps)
    return np.asarray(pred, dtype=float), fitted

  if model_name == "ARIMA":
    fitted = ARIMA(series, order=(int(p_val), int(d_val), int(q_val))).fit()
    pred = fitted.forecast(steps=steps)
    return np.asarray(pred, dtype=float), fitted

  if model_name == "SARIMA":
    fitted = SARIMAX(
        series,
        order=(int(p_val), int(d_val), int(q_val)),
        seasonal_order=(int(P_val), int(D_val), int(Q_val), int(s_val)),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    pred = fitted.forecast(steps=steps)
    return np.asarray(pred, dtype=float), fitted

  raise ValueError(f"Unsupported model: {model_name}")


# --- 3. EXPLORATION & STATIONARITY (ADF TEST) ---
st.subheader("Series Overview & Stationarity Check (ADF Test)")

col_plot, col_adf = st.columns([2, 1])

with col_plot:
  fig, ax = plt.subplots(figsize=(9, 3.8))
  ax.plot(df.index, df["Value"], color="#1f77b4", label="Original Series")
  ax.set_title(f"Time Series Plot ({target_col})")
  ax.set_xlabel("Date")
  ax.set_ylabel("Value")
  ax.legend()
  st.pyplot(fig)
  plt.close(fig)

with col_adf:
  adf_stat, p_val, used_lag, n_obs, crit_vals, _ = adfuller(
      df["Value"].dropna()
  )
  st.metric("ADF Statistic", f"{adf_stat:.4f}")
  st.metric("p-value", f"{p_val:.4f}")
  if p_val > 0.05:
    st.warning(
        "p > 0.05: Non-stationary. Use differencing (`d >= 1`), ARIMA, or"
        " SARIMA."
    )
  else:
    st.success("p <= 0.05: Series appears stationary.")

with st.expander("View Differenced Series & ACF / PACF Plots"):
  diff_order = max(1, int(d))
  series_diff = df["Value"].diff(diff_order).dropna()

  adf_d_stat, p_d_val, *_ = adfuller(series_diff)
  st.write(
      f"**Differenced (order={diff_order}) ADF Statistic:** `{adf_d_stat:.4f}`"
      f" | **p-value:** `{p_d_val:.4f}`"
  )

  fig_d, axes = plt.subplots(1, 3, figsize=(14, 3.5))
  axes[0].plot(series_diff.index, series_diff.values, color="#ff7f0e")
  axes[0].set_title(f"Differenced Series (d={diff_order})")
  plot_acf(
      series_diff,
      ax=axes[1],
      lags=min(20, len(series_diff) // 2 - 1),
  )
  plot_pacf(
      series_diff,
      ax=axes[2],
      lags=min(20, len(series_diff) // 2 - 1),
      method="ywm",
  )
  st.pyplot(fig_d)
  plt.close(fig_d)

# --- 4. TRAIN / TEST VALIDATION & FORECASTING ---
st.subheader("Model Evaluation & Future Forecast")

split_idx = int(len(df) * (1 - test_ratio))
train_series = df.iloc[:split_idx]["Value"]
test_series = df.iloc[split_idx:]["Value"]
future_index = pd.date_range(
    start=df.index[-1], periods=int(forecast_steps) + 1, freq=working_freq
)[1:]

model_names = ["AR", "MA", "ARMA", "ARIMA", "SARIMA"]
models_to_run = model_names if model_choice == "Compare All Models" else [
    model_choice
]

if st.button("Run Model(s)", type="primary", use_container_width=True):
  metrics_rows = []
  forecasts_dict = {}
  last_fitted_obj = None

  for m_name in models_to_run:
    try:
      val_pred, _ = fit_and_forecast_single(
          m_name,
          train_series,
          steps=len(test_series),
          p_val=p,
          d_val=d,
          q_val=q,
          P_val=P,
          D_val=D,
          Q_val=Q,
          s_val=s,
      )
      full_pred, fitted_full = fit_and_forecast_single(
          m_name,
          df["Value"],
          steps=int(forecast_steps),
          p_val=p,
          d_val=d,
          q_val=q,
          P_val=P,
          D_val=D,
          Q_val=Q,
          s_val=s,
      )

      rmse = float(np.sqrt(mean_squared_error(test_series, val_pred)))
      mae = float(mean_absolute_error(test_series, val_pred))

      metrics_rows.append({
          "Model": m_name,
          "Test_RMSE": round(rmse, 2),
          "Test_MAE": round(mae, 2),
      })
      forecasts_dict[m_name] = full_pred
      last_fitted_obj = fitted_full
    except Exception as exc:
      st.warning(f"{m_name} failed with current parameters: {exc}")

  if not metrics_rows:
    st.error(
        "No model could fit with the current lag/order settings. Try smaller"
        " orders."
    )
    st.stop()

  metrics_df = pd.DataFrame(metrics_rows).sort_values(
      by="Test_RMSE", ascending=True
  )
  st.markdown("### Validation Leaderboard (Sorted by Lowest Test RMSE)")
  st.dataframe(metrics_df, use_container_width=True, hide_index=True)

  fig_fc, ax_fc = plt.subplots(figsize=(11, 4.5))
  ax_fc.plot(
      train_series.index,
      train_series.values,
      label="Train",
      color="#1f77b4",
  )
  ax_fc.plot(
      test_series.index,
      test_series.values,
      label="Test (Actual)",
      color="#2ca02c",
  )

  for m_name, fc_vals in forecasts_dict.items():
    ax_fc.plot(
        future_index, fc_vals, marker="o", linestyle="--", label=f"{m_name} Forecast"
    )

  ax_fc.set_title("Historical Data & Future Forecasts")
  ax_fc.set_xlabel("Date")
  ax_fc.set_ylabel("Value")
  ax_fc.legend()
  st.pyplot(fig_fc)
  plt.close(fig_fc)

  fc_table = pd.DataFrame(forecasts_dict, index=future_index)
  fc_table.index.name = "Forecast_Date"
  st.markdown("### Future Forecast Values")
  st.dataframe(fc_table.round(2), use_container_width=True)

  if model_choice != "Compare All Models" and last_fitted_obj is not None:
    with st.expander(f"View {model_choice} Model Summary"):
      st.text(last_fitted_obj.summary().as_text())