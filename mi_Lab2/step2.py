# step2_preprocess.py
# Step 2: Prepare data for clustering
#   2.1 Low-pass filter 40 Hz (remove high frequency noise)
#   2.2 Extract features from each EEG channel
#       - time domain: mean, std, min, max, range, skewness, kurtosis,
#                      line length, zero crossing
#       - frequency domain: band power of delta, theta, alpha, beta, gamma
# Input : results/features_clean.csv
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

IN_DIR = "results"
OUT_DIR = "results"
FS = 250.0          # sampling rate (Hz) - adjust if your recording uses a different rate
CUTOFF = 40.0       # low-pass cutoff (Hz)

# EEG frequency bands (Hz)
BANDS = {
    "delta": [0.5, 4],
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 40],
}


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS, order=4):
    # butterworth low-pass filter
    nyq = fs / 2
    if cutoff >= nyq:
        return signal
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal, fs=FS):
    # power spectral density with Welch method
    nperseg = min(256, len(signal))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg)
    powers = {}
    step = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    for name in BANDS:
        low = BANDS[name][0]
        high = BANDS[name][1]
        idx = (freqs >= low) & (freqs < high)
        # area under PSD curve = sum(psd) * frequency step
        powers[name] = np.sum(psd[idx]) * step
    return powers


def extract_features(signal, fs=FS):
    f = {}
    # time domain
    f["mean"] = np.mean(signal)
    f["std"] = np.std(signal)
    f["min"] = np.min(signal)
    f["max"] = np.max(signal)
    f["range"] = np.max(signal) - np.min(signal)
    f["skewness"] = skew(signal)
    f["kurtosis"] = kurtosis(signal)
    f["line_length"] = np.sum(np.abs(np.diff(signal)))
    f["zero_cross"] = np.sum(np.diff(np.sign(signal - np.mean(signal))) != 0)

    # frequency domain (log scale because power values are very different)
    powers = band_power(signal, fs=fs)
    total = sum(powers.values())
    for name in powers:
        f["log_" + name] = np.log10(powers[name] + 1e-10)
        f["rel_" + name] = powers[name] / total if total > 0 else 0.0
    return f


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    in_path = os.path.join(IN_DIR, "features_clean.csv")
    raw = pd.read_csv(in_path)
    channel_cols = list(raw.columns)
    print("Clean data:", raw.shape, "| Channels:", len(channel_cols))

    feature_rows = []
    for ch in channel_cols:
        signal = raw[ch].values.astype(float)
        signal = lowpass_filter(signal, cutoff=CUTOFF, fs=FS)
        feats = extract_features(signal, fs=FS)
        feats["channel"] = ch
        feature_rows.append(feats)

    features = pd.DataFrame(feature_rows)

    # move channel to the front
    cols = ["channel"] + [c for c in features.columns if c != "channel"]
    features = features[cols]

    out_path = os.path.join(OUT_DIR, "eeg_features.csv")
    features.to_csv(out_path, index=False)
    print("Feature table:", features.shape)
    print("Saved ->", out_path)
