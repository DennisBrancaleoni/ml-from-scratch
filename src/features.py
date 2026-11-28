# Time-domain and frequency-domain features 

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from src.config import FREQ_BANDS_HZ, SAMPLING_RATE_HZ, SIGNAL_COLUMNS, WELCH_NPERSEG

TIME_FEATURES = ["mean", "std", "min", "max", "ptp", "skew", "kurtosis"]  # ptp = peak-to-peak
FREQ_FEATURES = [f"band_{low}_{high}" for low, high in FREQ_BANDS_HZ] + ["dominant_freq"]
FEATURE_TYPES = TIME_FEATURES + FREQ_FEATURES


def feature_names(): 
    # Column names, in the same order as the values returned by window_features
    return [f"{col}_{feat}" for feat in FEATURE_TYPES for col in SIGNAL_COLUMNS]

def time_features(segment): 
    # Time domain features of one window

    # segment: array of shape (n_samples, n_channels)
    # Returns an array of 7 * n_channels values (one block of n_channels per feature)

    return np.concatenate([
        segment.mean(axis=0),
        segment.std(axis=0),
        segment.min(axis=0),
        segment.max(axis=0),
        np.ptp(segment, axis=0),
        skew(segment, axis=0),
        kurtosis(segment, axis=0), # excess kurtosis: 0 for a normal distribution
    ])

def frequency_features(segment): 
    # Frequency-domain features of one window: log10 band energies and dominant frequency
    # Welch estimate of the power spectral density (the mean is removed by default, so gravity does not end up in the lowest band)
    freqs, psd = welch(segment, fs=SAMPLING_RATE_HZ, nperseg=WELCH_NPERSEG, axis=0)

    band_values = []
    for low, high in FREQ_BANDS_HZ:
        in_band = (freqs > low) & (freqs <= high)
        energy = psd[in_band].sum(axis=0) * (freqs[1] - freqs[0])   # approximate integral
        band_values.append(np.log10(energy + 1e-12))                 # 1e-12 avoids log10(0)

    dominant = freqs[1:][psd[1:].argmax(axis=0)]  # frequency of the highest peak, skipping 0 Hz
    return np.concatenate(band_values + [dominant])

def window_features(segment):
    # All features of one window, as a single array of 216 values (for 18 channels)
    return np.concatenate([time_features(segment), frequency_features(segment)])


def extract_features(df, windows):
    """Feature table with one row per window.

    df: all recordings (output of load_all).
    windows: windows to describe (output of filter_windows); `start` and `end` are row positions inside each recording.
    Returns a DataFrame with the same index as `windows`, so that it can be joined to it """
    rows, index = [], []
    for rec_id, wins in windows.groupby("recording_id"):
        values = df.loc[df["recording_id"] == rec_id, SIGNAL_COLUMNS].to_numpy()
        for start, end in zip(wins["start"], wins["end"]):
            rows.append(window_features(values[start:end]))
        index += list(wins.index)
    return pd.DataFrame(np.vstack(rows), index=index, columns=feature_names())
