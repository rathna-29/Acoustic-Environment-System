"""
features.py
------------
Shared audio feature extraction used by BOTH the training script and the
live Flask backend, so the model always sees features computed the same way.
"""

import numpy as np
import librosa


def extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract a fixed-length feature vector from a raw audio waveform.

    Features:
      - 13 MFCCs (mean + std)      -> 26
      - Spectral centroid (mean+std) -> 2
      - Spectral bandwidth (mean+std) -> 2
      - Zero crossing rate (mean+std) -> 2
      - RMS energy (mean+std)       -> 2
    Total: 34 features
    """
    audio = audio.astype(np.float32)
    if len(audio) < sr * 0.5:
        # pad very short clips
        audio = np.pad(audio, (0, int(sr * 0.5) - len(audio)))

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(audio)
    rms = librosa.feature.rms(y=audio)

    feat = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        [centroid.mean(), centroid.std()],
        [bandwidth.mean(), bandwidth.std()],
        [zcr.mean(), zcr.std()],
        [rms.mean(), rms.std()],
    ])
    return feat


def rms_to_db(audio: np.ndarray, ref: float = 1e-6) -> float:
    """
    Convert an audio buffer's RMS energy into an approximate decibel (dBFS-ish)
    reading, scaled into a human-familiar ~30-100 dB range for display.
    NOTE: This is a relative/approximate level (based on mic input signal),
    not a calibrated SPL (sound pressure level) measurement. A real SPL
    reading needs a calibrated microphone.
    """
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-12
    db = 20 * np.log10(rms / ref)
    # map roughly into a familiar 30-110 dB range for display purposes
    db_scaled = np.clip(db * 0.6 + 40, 20, 120)
    return float(db_scaled)
