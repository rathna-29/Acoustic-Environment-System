"""
generate_synthetic_dataset.py
------------------------------
Generates synthetic audio signals that approximate the spectral/temporal
character of each noise category, so the classifier pipeline can be trained
and demoed WITHOUT needing to download a large dataset (e.g. UrbanSound8K).

IMPORTANT: This is a placeholder dataset for demo purposes so the whole
pipeline runs end-to-end. For a real final-year submission, swap this out
for real recordings (see README section "Using a real dataset").
"""

import numpy as np
import os

SR = 22050          # sample rate
DURATION = 3.0       # seconds per sample
N_SAMPLES_PER_CLASS = 120

CLASSES = [
    "traffic",
    "construction",
    "generator",
    "dog_barking",
    "siren",
    "loud_music",
    "conversation",
]

rng = np.random.default_rng(42)


def _t():
    return np.linspace(0, DURATION, int(SR * DURATION), endpoint=False)


def gen_traffic():
    # broadband low-frequency rumble + occasional engine whines
    t = _t()
    sig = rng.normal(0, 1, t.shape)
    # low-pass-ish by summing low freq sines
    for f in [40, 60, 90, 120]:
        sig += 0.6 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    sig *= 0.3
    return sig


def gen_construction():
    # periodic impact hits (hammering) + broadband noise
    t = _t()
    sig = 0.15 * rng.normal(0, 1, t.shape)
    hit_interval = rng.uniform(0.3, 0.6)
    for start in np.arange(0, DURATION, hit_interval):
        idx = int(start * SR)
        width = int(0.03 * SR)
        if idx + width < len(sig):
            envelope = np.exp(-np.linspace(0, 12, width))
            sig[idx:idx + width] += envelope * rng.uniform(0.8, 1.2)
    return sig


def gen_generator():
    # strong steady hum at a fixed low frequency + harmonics
    t = _t()
    base = rng.uniform(90, 130)
    sig = np.zeros_like(t)
    for h in [1, 2, 3, 4]:
        sig += (1.0 / h) * np.sin(2 * np.pi * base * h * t)
    sig += 0.1 * rng.normal(0, 1, t.shape)
    return sig * 0.4


def gen_dog_barking():
    # short sharp bursts, mid-high frequency, sparse
    t = _t()
    sig = 0.05 * rng.normal(0, 1, t.shape)
    n_barks = rng.integers(3, 7)
    for _ in range(n_barks):
        start = rng.uniform(0, DURATION - 0.2)
        idx = int(start * SR)
        width = int(0.15 * SR)
        if idx + width < len(sig):
            bark_t = np.linspace(0, 0.15, width)
            freq = rng.uniform(400, 900)
            envelope = np.exp(-np.linspace(0, 8, width))
            sig[idx:idx + width] += envelope * np.sin(2 * np.pi * freq * bark_t) * rng.uniform(0.7, 1.0)
    return sig


def gen_siren():
    # smooth frequency sweep (wailing siren)
    t = _t()
    f0, f1 = 600, 1200
    sweep_rate = rng.uniform(0.5, 1.0)
    freq = f0 + (f1 - f0) * 0.5 * (1 + np.sin(2 * np.pi * sweep_rate * t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = 0.8 * np.sin(phase)
    sig += 0.05 * rng.normal(0, 1, t.shape)
    return sig


def gen_loud_music():
    # strong rhythmic bass beat + mid-range tones
    t = _t()
    bpm = rng.uniform(100, 140)
    beat_interval = 60.0 / bpm
    sig = 0.1 * rng.normal(0, 1, t.shape)
    for start in np.arange(0, DURATION, beat_interval):
        idx = int(start * SR)
        width = int(0.12 * SR)
        if idx + width < len(sig):
            envelope = np.exp(-np.linspace(0, 6, width))
            sig[idx:idx + width] += envelope * np.sin(2 * np.pi * 80 * np.linspace(0, 0.12, width))
    for f in [220, 440, 660]:
        sig += 0.15 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return sig


def gen_conversation():
    # amplitude-modulated mid-frequency noise (speech-like envelope)
    t = _t()
    carrier = rng.normal(0, 1, t.shape)
    mod_freq = rng.uniform(2, 5)  # syllable rate
    envelope = 0.5 * (1 + np.sin(2 * np.pi * mod_freq * t)) ** 2
    sig = carrier * envelope
    sig *= 0.25
    return sig


GENERATORS = {
    "traffic": gen_traffic,
    "construction": gen_construction,
    "generator": gen_generator,
    "dog_barking": gen_dog_barking,
    "siren": gen_siren,
    "loud_music": gen_loud_music,
    "conversation": gen_conversation,
}


def build_dataset():
    X_audio = []
    y = []
    for label, gen_fn in GENERATORS.items():
        for _ in range(N_SAMPLES_PER_CLASS):
            audio = gen_fn().astype(np.float32)
            # normalize
            peak = np.max(np.abs(audio)) + 1e-9
            audio = audio / peak * rng.uniform(0.3, 1.0)
            X_audio.append(audio)
            y.append(label)
    return X_audio, y, SR


if __name__ == "__main__":
    X_audio, y, sr = build_dataset()
    print(f"Generated {len(X_audio)} synthetic samples across {len(set(y))} classes at {sr} Hz")
