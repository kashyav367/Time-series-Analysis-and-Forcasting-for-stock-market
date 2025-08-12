import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timedelta
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import math

# ---------------- App settings ---------------- #
st.set_page_config(page_title="📈 TCS Stock Forecast", layout="wide")
st.title("📈 TCS Stock Forecasting App")

# ---------------- Load Data ---------------- #
try:
    df = pd.read_csv("TCS_Historical_Cleaned.csv")
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    df.set_index('Date', inplace=True)

    if 'Price' not in df.columns:
        st.error("❌ 'Price' column not found. Available columns: " + ", ".join(df.columns))
        st.stop()

    st.success("✅ File loaded successfully!")
except FileNotFoundError:
    st.error("❌ CSV file not found.")
    st.stop()

# ---------------- Prediction Mode ---------------- #
prediction_type = st.radio("📆 Select Prediction Type:", ["Short-Term (60 days)", "Long-Term (2 years)"])

# ---------------- Prepare Data ---------------- #
if prediction_type == "Long-Term (2 years)":
    df_monthly = df['Price'].resample('MS').mean()
    train_monthly = df_monthly[:-24]
    test_monthly = df_monthly[-24:]

    df_daily = df['Price'].asfreq('D').fillna(method='ffill')
    train_daily = df_daily[:-730]
    test_daily = df_daily[-730:]
    freq = 'MS'
else:
    df_short = df['Price'].last("3Y").asfreq('D').fillna(method='ffill')
    freq = 'D'

# ---------------- Model selection ---------------- #
model_choice = st.selectbox("📊 Choose Forecasting Model", ["ARIMA", "Prophet", "LSTM"])

# ---------------- Forecasting Models ---------------- #
def forecast_arima(train, test, short_term=False):
    if short_term:
        order = (3, 1, 2)  # short-term optimized
    else:
        order = (5, 1, 3)  # long-term optimized
    model = ARIMA(train, order=order)
    model_fit = model.fit()
    return model_fit.forecast(steps=len(test))

def forecast_prophet(train, test, freq='D', short_term=False):
    train_df = train.reset_index()
    train_df.columns = ['ds', 'y']
    
    if short_term:
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_mode='additive'
        )
    else:
        model = Prophet(yearly_seasonality=True, daily_seasonality=(freq == 'D'))
    
    model.fit(train_df)
    future = model.make_future_dataframe(periods=len(test), freq=freq)
    forecast = model.predict(future)
    return forecast.set_index('ds')['yhat'][-len(test):]

def forecast_lstm_short_term(series, forecast_days=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(series.values.reshape(-1, 1))

    def create_sequences(data, window_size):
        X, y = [], []
        for i in range(window_size, len(data)):
            X.append(data[i - window_size:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    window_size = 60
    X, y = create_sequences(scaled_data, window_size)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    # Short-Term LSTM Model (updated architecture)
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(window_size, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    y_pred = model.predict(X_test)
    y_pred = scaler.inverse_transform(y_pred.reshape(-1, 1))
    y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

    last_sequence = scaled_data[-window_size:]
    future_prices = []
    for _ in range(forecast_days):
        input_seq = last_sequence.reshape(1, window_size, 1)
        pred = model.predict(input_seq, verbose=0)[0, 0]
        future_prices.append(pred)
        last_sequence = np.append(last_sequence[1:], [[pred]], axis=0)

    future_prices = scaler.inverse_transform(np.array(future_prices).reshape(-1, 1))
    return y_test_rescaled, y_pred, future_prices

def forecast_lstm_long_term(train, steps_ahead=730):
    data = np.array(train).reshape(-1, 1)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X, y = [], []
    look_back = 60
    for i in range(look_back, len(data_scaled)):
        X.append(data_scaled[i-look_back:i])
        y.append(data_scaled[i])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(1)
        ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)

    input_seq = data_scaled[-look_back:]
    predictions = []
    for _ in range(steps_ahead):
        input_reshaped = input_seq.reshape(1, look_back, 1)
        pred = model.predict(input_reshaped, verbose=0)
        predictions.append(pred[0][0])
        input_seq = np.append(input_seq[1:], pred, axis=0)

    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

# ---------------- Run Forecast ---------------- #
if st.button("Generate Forecast"):
    if model_choice == "ARIMA":
        if prediction_type == "Long-Term (2 years)":
            train, test = train_monthly, test_monthly
            forecast = forecast_arima(train, test, short_term=False)
        else:
            train = df_short[:-60]
            test = df_short[-60:]
            forecast = forecast_arima(train, test, short_term=True)

    elif model_choice == "Prophet":
        if prediction_type == "Long-Term (2 years)":
            train, test = train_monthly, test_monthly
            forecast = forecast_prophet(train, test, freq='MS', short_term=False)
        else:
            train = df_short[:-60]
            test = df_short[-60:]
            forecast = forecast_prophet(train, test, freq='D', short_term=True)

    elif model_choice == "LSTM":
        if prediction_type == "Long-Term (2 years)":
            train, test = train_daily, test_daily
            forecast = forecast_lstm_long_term(train, steps_ahead=730)
            forecast = pd.Series(forecast, index=test.index)
            forecast = forecast.resample('MS').mean()
            test = test.resample('MS').mean()
        else:
            y_test_rescaled, y_pred, future_prices = forecast_lstm_short_term(df_short, forecast_days=60)
            test = pd.Series(y_test_rescaled.flatten(), index=df_short.index[-len(y_test_rescaled):])
            forecast = pd.Series(y_pred.flatten(), index=test.index)

    forecast = pd.Series(forecast, index=test.index)
    rmse = math.sqrt(mean_squared_error(test, forecast))

    # ---------------- Plot ---------------- #
    st.subheader(f"🔮 {model_choice} Forecast ({prediction_type})")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df_short if prediction_type == "Short-Term (60 days)" else train, label="Training Data", color='blue')
    ax.plot(test, label="Test Data", color='orange')
    ax.plot(forecast, label="Forecast", color='red', linestyle='--')
    ax.axvspan(test.index[0], test.index[-1], color='gray', alpha=0.1)
    ax.set_title(f"{model_choice} Forecast ({prediction_type}) - RMSE: {rmse:.2f}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    if model_choice == "LSTM" and prediction_type == "Short-Term (60 days)":
        future_index = pd.date_range(start=test.index[-1] + timedelta(days=1), periods=60, freq='D')
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.plot(future_index, future_prices, label="Future 60-Day Forecast", color='green')
        ax2.set_title("LSTM Future 60-Day Forecast")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Price")
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)

    forecast_df = pd.DataFrame({"Actual": test, "Forecast": forecast})
    st.subheader("📋 Forecast vs Actual")
    st.dataframe(forecast_df.style.format("{:.2f}"))