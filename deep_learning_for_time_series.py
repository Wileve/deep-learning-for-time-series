
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# --- Configuration ---
SEQUENCE_LENGTH = 10
PREDICTION_HORIZON = 1
LSTM_UNITS = 50
EPOCHS = 50
BATCH_SIZE = 32

# --- Generate Synthetic Time Series Data ---
def generate_time_series(num_points=1000):
    time = np.arange(0, num_points)
    amplitude = np.sin(time * 0.05) + np.cos(time * 0.02) * 0.5
    noise = np.random.normal(0, 0.1, num_points)
    data = amplitude + noise
    return data.reshape(-1, 1)

data = generate_time_series(1000)

# --- Data Preprocessing ---
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

def create_sequences(data, seq_length, pred_horizon):
    xs, ys = [], []
    for i in range(len(data) - seq_length - pred_horizon + 1):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length + pred_horizon - 1]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

X, y = create_sequences(scaled_data, SEQUENCE_LENGTH, PREDICTION_HORIZON)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Build LSTM Model ---
model = Sequential([
    LSTM(LSTM_UNITS, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(LSTM_UNITS, activation='relu'),
    Dropout(0.2),
    Dense(PREDICTION_HORIZON)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# --- Train Model ---
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1, verbose=0)

# --- Evaluate Model ---
loss = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {loss:.4f}")

# --- Make Predictions ---
predictions = model.predict(X_test)

# Inverse transform to original scale
predictions = scaler.inverse_transform(predictions)
y_test_inv = scaler.inverse_transform(y_test)

# --- Plot Results ---
plt.figure(figsize=(12, 6))
plt.plot(y_test_inv, label='Actual Data')
plt.plot(predictions, label='Predicted Data')
plt.title('Time Series Forecasting with LSTM')
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend()
plt.savefig(os.path.join(repo1_name, "forecast_results.png"))
plt.close()

print("Time series forecasting complete. Results saved to forecast_results.png")
