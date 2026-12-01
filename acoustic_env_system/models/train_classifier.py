"""
train_classifier.py
--------------------
Trains the sound classification model.

Uses RandomForestClassifier on hand-crafted audio features (MFCCs, spectral
centroid, bandwidth, ZCR, RMS). This is more reliable to train quickly than
a CNN when your dataset is small/synthetic, and it's what the rest of the
pipeline (features.py, app.py) is wired up to use.

If you get a REAL dataset (e.g. UrbanSound8K), you can:
  1) Point build_dataset_from_folder() at your labeled .wav folder instead
     of the synthetic generator, and re-run this script — everything else
     (Flask app, dashboard) keeps working unchanged.
  2) OR swap this out entirely for a CNN trained on mel-spectrograms with
     TensorFlow/Keras (see cnn_alternative.py for a template).
"""

import os
import sys
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(__file__))
from generate_synthetic_dataset import build_dataset
from features import extract_features

MODEL_PATH = os.path.join(os.path.dirname(__file__), "sound_classifier.joblib")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.joblib")


def main():
    print("Generating training audio...")
    X_audio, y, sr = build_dataset()

    print("Extracting features...")
    X = np.array([extract_features(a, sr) for a in X_audio])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    )
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    print("\nClassification report on held-out test set:")
    print(classification_report(y_test, y_pred))

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved scaler to {SCALER_PATH}")


if __name__ == "__main__":
    main()
