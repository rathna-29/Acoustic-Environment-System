# AI-Based Smart Acoustic Environment System for Remote Workers

A working implementation of the project: real-time mic-based noise monitoring,
AI sound classification, noise prediction, recommendations, and a live dashboard.

This README is a step-by-step guide to run it, plus notes on what's a
production-ready piece vs. what's a documented placeholder for a demo.

---

## 1. How it's built (maps to your original spec)

| Your module               | File(s)                                   |
|----------------------------|--------------------------------------------|
| Audio Capture Module       | `static/js/app.js` (browser mic capture)  |
| Noise Detection Module     | `models/features.py` → `rms_to_db()`      |
| Sound Classification Module| `models/train_classifier.py`, `models/features.py`, used live in `app.py` |
| Noise Prediction Module    | `prediction.py`                           |
| Recommendation Module      | `recommendations.py`                      |
| Dashboard Module           | `templates/index.html`, `static/js/app.js`, Chart.js |
| Database                   | `database.py` (SQLite)                    |
| Backend                    | `app.py` (Flask)                          |

**Key design choice you should understand:** the browser captures raw
microphone audio using the Web Audio API and sends it to Flask as plain
numbers (no video/audio file conversion, no ffmpeg needed). Flask uses
`librosa` to extract audio features and a trained model to classify the
sound and estimate the noise level, then stores it in SQLite.

**Classifier choice:** the spec mentions a CNN. I used a `RandomForestClassifier`
on hand-crafted audio features (MFCCs, spectral centroid/bandwidth, ZCR, RMS)
instead. Reason: a CNN needs a real labeled audio dataset (e.g. UrbanSound8K)
and meaningful training time/GPU to be worth it; RandomForest on features
trains in seconds and is what's demoed here. Section 6 shows exactly how to
swap in a real CNN once you have a dataset — the rest of the app doesn't
need to change.

**Training data:** there's no internet dataset bundled here, so
`models/generate_synthetic_dataset.py` synthesizes audio that mimics each
category's spectral pattern (e.g. generator = steady low hum + harmonics,
dog barking = short sharp bursts) purely with NumPy signal generation. It's
enough to get the whole pipeline working end-to-end and demoable, but it is
**not real-world audio** — see Section 6 for upgrading to a real dataset for
your final submission.

---

## 2. Requirements

- Python 3.9–3.12
- A working microphone
- Chrome, Edge, or Firefox (getUserMedia mic access)
- **Important:** browsers only allow microphone access on `https://` or on
  `http://localhost` / `http://127.0.0.1`. Running on `localhost` (as this
  guide does) is fine — you do NOT need HTTPS for local testing.

---

## 3. Setup — step by step

```bash
# 1. Unzip the project and enter it
cd acoustic_env_system

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the sound classifier (takes ~10-20 seconds)
python models/train_classifier.py
# This creates models/sound_classifier.joblib and models/scaler.joblib

# 5. Run the app
python app.py
```

You should see:
```
Starting AI-Based Smart Acoustic Environment System on http://127.0.0.1:5000
```

Open **http://127.0.0.1:5000** in your browser.

## 4. Using it

1. Click **"Start Monitoring"** — your browser will ask for microphone
   permission. Allow it.
2. Every ~3 seconds, an audio chunk is sent to the backend, classified, and
   the dashboard updates: current dB level, detected sound category,
   history chart, predicted noise for the next 6 hours, recommendations,
   and a 24h category breakdown.
3. Because the classifier is trained on *synthetic* approximations of each
   sound (not your real voice/room), don't expect it to be highly accurate
   on your real microphone — it will mostly bucket things by loudness and
   rough spectral shape. This is expected for a demo model; see Section 6.
4. Predictions start as "hourly average" (works from reading #1) and will
   automatically switch to LSTM-based forecasting once you have 200+ stored
   readings AND have `tensorflow` installed (uncomment it in
   `requirements.txt` and `pip install` again).

## 5. Project structure

```
acoustic_env_system/
├── app.py                     # Flask backend, all API routes
├── database.py                 # SQLite storage layer
├── prediction.py               # Noise forecasting (hourly-avg + optional LSTM)
├── recommendations.py          # Rule-based recommendation engine
├── requirements.txt
├── models/
│   ├── generate_synthetic_dataset.py   # Synthetic training audio generator
│   ├── features.py                     # Shared feature extraction (train + live)
│   ├── train_classifier.py             # Trains + saves the RandomForest model
│   ├── sound_classifier.joblib         # (created after training)
│   └── scaler.joblib                   # (created after training)
├── templates/
│   └── index.html              # Dashboard page
├── static/
│   ├── js/app.js                # Mic capture + dashboard charts (Chart.js)
│   └── css/style.css
└── data/
    └── noise_data.db            # (created on first run)
```

## 6. Upgrading from demo → real submission-grade system

These are the pieces to swap out; the rest of the app keeps working as-is.

**A. Use a real audio dataset instead of synthetic data**
Download a labeled environmental sound dataset such as
[UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) or
[ESC-50](https://github.com/karolpiczak/ESC-50). Write a loader that reads
`.wav` files + labels into the same `(X_audio, y, sr)` shape that
`generate_synthetic_dataset.build_dataset()` returns, then feed it through
the same `extract_features()` pipeline in `train_classifier.py`. No other
file needs to change.

**B. Swap RandomForest for a real CNN**
Once you have real audio, converting each clip to a mel-spectrogram
(`librosa.feature.melspectrogram`) and feeding 2D spectrogram "images" into
a small Keras CNN (`Conv2D` → `MaxPooling2D` → `Dense`) is the standard
approach — this matches the "CNN" in your original spec. Save the trained
Keras model with `model.save()`, and in `app.py` load it with
`tf.keras.models.load_model()` instead of `joblib.load()`, replacing the
`.predict()` call accordingly.

**C. Get a real dB / SPL reading**
`rms_to_db()` currently gives a *relative* noise reading from your mic's
raw signal, scaled to look like familiar dB numbers — it is not a
calibrated Sound Pressure Level. For a genuinely calibrated reading you'd
need a calibrated microphone/reference tone, which is out of scope for a
laptop mic but worth mentioning as a known limitation in your report.

**D. Real LSTM prediction**
`prediction.py` already has a working LSTM path (`_lstm_predict`) that
activates automatically once you have 200+ readings and TensorFlow
installed — just let the system run and collect real data over days, or
lower `MIN_READINGS_FOR_LSTM` in `prediction.py` to test it sooner with
less data (accuracy will be worse with a small history).

## 7. Troubleshooting

- **"Model not found" error on startup** → you skipped step 4; run
  `python models/train_classifier.py` first.
- **Mic permission popup doesn't appear / mic doesn't work** → make sure
  you're on `http://127.0.0.1:5000` or `http://localhost:5000`, not a raw
  IP like `http://192.168.x.x:5000` (browsers block mic access there
  without HTTPS).
- **No sound classified / everything says "quiet"** → your mic input is
  below the silence threshold (30 dB scaled). Speak up or make noise near
  the mic, or lower the threshold in `app.py` (`if noise_db < 30`).
- **`ModuleNotFoundError: No module named 'librosa'` etc.** → make sure
  your virtual environment is activated and `pip install -r
  requirements.txt` completed without errors.

## 8. For your report / viva

Be upfront that:
- The classifier is trained on **synthetically generated** audio approximating
  each category (documented in `generate_synthetic_dataset.py`), as a stand-in
  for a labeled real-world dataset that wasn't available in this environment.
- The dB reading is a **relative** loudness measure from the mic signal, not
  a calibrated SPL measurement.
- Prediction uses a statistically simple hourly-average model until enough
  history accumulates for LSTM forecasting to be meaningful.

These are reasonable, well-documented engineering trade-offs for a
functioning prototype — examiners generally respond well to a system that
runs end-to-end with honestly stated limitations, over one that claims
more than it delivers.
