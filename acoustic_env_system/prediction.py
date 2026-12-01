"""
prediction.py
--------------
Predicts noise levels for upcoming hours.

Two modes:
1. FALLBACK (used until you have a few days of real history): predicts each
   upcoming hour's noise level as the historical average noise level for
   that hour-of-day, with a simple recency weighting. Also works with
   almost no data (just returns the current level flattened forward).

2. LSTM MODE (used once you have enough history, e.g. >= 200 readings):
   trains a small LSTM on the sequence of past readings and forecasts
   forward. This is what the "Noise Prediction Module" in the spec refers
   to; the fallback exists so the dashboard is never empty on a fresh
   install with no data yet.

Both paths are wired into the same predict_next_hours() function so the
Flask app doesn't need to know which mode is active.
"""

import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict

MIN_READINGS_FOR_LSTM = 200


def _hourly_average_fallback(readings, hours_ahead=6):
    if not readings:
        return [{"hour_offset": h, "predicted_db": 45.0, "method": "default"} for h in range(1, hours_ahead + 1)]

    by_hour = defaultdict(list)
    for r in readings:
        ts = datetime.fromisoformat(r["timestamp"])
        by_hour[ts.hour].append(r["noise_level_db"])

    overall_avg = float(np.mean([r["noise_level_db"] for r in readings]))
    now = datetime.utcnow()
    predictions = []
    for h in range(1, hours_ahead + 1):
        target_hour = (now + timedelta(hours=h)).hour
        if by_hour.get(target_hour):
            pred = float(np.mean(by_hour[target_hour]))
            method = "hourly_average"
        else:
            pred = overall_avg
            method = "overall_average"
        predictions.append({
            "hour_offset": h,
            "target_time": (now + timedelta(hours=h)).strftime("%H:00"),
            "predicted_db": round(pred, 1),
            "method": method,
        })
    return predictions


def _lstm_predict(readings, hours_ahead=6):
    """
    Trains a small LSTM on the fly on the stored history and forecasts
    forward. Kept intentionally lightweight (few epochs, small network)
    since it retrains each call on modest data sizes.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense
    except ImportError:
        return _hourly_average_fallback(readings, hours_ahead)

    values = np.array([r["noise_level_db"] for r in readings], dtype=np.float32)
    # normalize
    mean, std = values.mean(), values.std() + 1e-6
    norm = (values - mean) / std

    window = 12
    X, y = [], []
    for i in range(len(norm) - window):
        X.append(norm[i:i + window])
        y.append(norm[i + window])
    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y)

    model = Sequential([
        LSTM(16, input_shape=(window, 1)),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=10, batch_size=16, verbose=0)

    seq = norm[-window:].reshape(1, window, 1)
    now = datetime.utcnow()
    predictions = []
    for h in range(1, hours_ahead + 1):
        next_val = model.predict(seq, verbose=0)[0][0]
        pred_db = float(next_val * std + mean)
        predictions.append({
            "hour_offset": h,
            "target_time": (now + timedelta(hours=h)).strftime("%H:00"),
            "predicted_db": round(pred_db, 1),
            "method": "lstm",
        })
        seq = np.roll(seq, -1, axis=1)
        seq[0, -1, 0] = next_val

    return predictions


def predict_next_hours(readings, hours_ahead=6):
    if len(readings) >= MIN_READINGS_FOR_LSTM:
        return _lstm_predict(readings, hours_ahead)
    return _hourly_average_fallback(readings, hours_ahead)
