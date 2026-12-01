"""
app.py
------
Main Flask backend for the AI-Based Smart Acoustic Environment System.

Endpoints:
  GET  /                 -> dashboard page
  POST /api/audio        -> receive raw PCM audio chunk from browser mic,
                             classify sound + measure noise level, store it
  GET  /api/history       -> recent readings (for the chart)
  GET  /api/predict       -> upcoming-hours noise prediction
  GET  /api/recommendations -> current recommendations
  GET  /api/stats         -> summary stats
"""

import os
import sys
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template

sys.path.append(os.path.join(os.path.dirname(__file__), "models"))
from features import extract_features, rms_to_db

import database
import prediction
import recommendations

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "sound_classifier.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")

_classifier = None
_scaler = None


def load_model():
    global _classifier, _scaler
    if not os.path.exists(CLASSIFIER_PATH):
        raise RuntimeError(
            "Model not found. Run 'python models/train_classifier.py' first."
        )
    _classifier = joblib.load(CLASSIFIER_PATH)
    _scaler = joblib.load(SCALER_PATH)


@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/api/audio", methods=["POST"])
def process_audio():
    """
    Expects JSON: { "samples": [float, ...], "sampleRate": 44100 }
    "samples" is raw PCM (mono, -1.0 to 1.0) captured in the browser.
    """
    data = request.get_json(force=True)
    samples = data.get("samples")
    sr = int(data.get("sampleRate", 44100))

    if not samples or len(samples) < sr * 0.3:
        return jsonify({"error": "audio chunk too short"}), 400

    audio = np.array(samples, dtype=np.float32)

    # librosa feature extraction expects a "reasonable" sample rate;
    # resample down to 22050 for consistency with training data
    target_sr = 22050
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    noise_db = rms_to_db(audio)

    feat = extract_features(audio, sr).reshape(1, -1)
    feat_scaled = _scaler.transform(feat)
    pred = _classifier.predict(feat_scaled)[0]
    proba = _classifier.predict_proba(feat_scaled)[0]
    confidence = float(np.max(proba))

    # Skip storing/classifying near-silence as a "sound event"
    if noise_db < 30:
        pred = "quiet"
        confidence = 1.0

    database.insert_reading(noise_db, pred, confidence)

    return jsonify({
        "noise_level_db": round(noise_db, 1),
        "sound_category": pred,
        "confidence": round(confidence, 2),
    })


@app.route("/api/history")
def history():
    limit = int(request.args.get("limit", 100))
    return jsonify(database.get_recent_readings(limit))


@app.route("/api/predict")
def predict():
    hours_ahead = int(request.args.get("hours", 6))
    readings = database.get_all_readings()
    preds = prediction.predict_next_hours(readings, hours_ahead)
    return jsonify(preds)


@app.route("/api/recommendations")
def recs():
    readings = database.get_recent_readings(1)
    if not readings:
        return jsonify({"recommendations": ["No data yet — start monitoring to get recommendations."]})
    latest = readings[-1]
    preds = prediction.predict_next_hours(database.get_all_readings(), 6)
    r = recommendations.get_recommendations(
        latest["noise_level_db"], latest["sound_category"], preds
    )
    return jsonify({"recommendations": r})


@app.route("/api/stats")
def stats():
    readings = database.get_readings_since(24)
    if not readings:
        return jsonify({"count": 0})
    levels = [r["noise_level_db"] for r in readings]
    categories = {}
    for r in readings:
        categories[r["sound_category"]] = categories.get(r["sound_category"], 0) + 1
    return jsonify({
        "count": len(readings),
        "avg_db": round(float(np.mean(levels)), 1),
        "max_db": round(float(np.max(levels)), 1),
        "min_db": round(float(np.min(levels)), 1),
        "category_counts": categories,
    })


if __name__ == "__main__":
    database.init_db()
    load_model()
    print("Starting AI-Based Smart Acoustic Environment System on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
