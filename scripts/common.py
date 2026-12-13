import numpy as np
import pandas as pd
from scipy import signal
from config import LAG_WINDOW


def title(text):
    print(f"\n{'=' * 55}\n{text}\n{'=' * 55}")


def cross_lag(x, y, dt_s, window=LAG_WINDOW):
    # Lag of x relative to y, in minutes, within +/- window samples.
    # Positive means x follows y. NaNs in x are interpolated first.
    x = pd.Series(x).interpolate(limit_direction="both").to_numpy()
    x = (x - x.mean()) / x.std()  # z-score: the peak becomes the Pearson r
    y = (y - y.mean()) / y.std()
    corr = signal.correlate(x, y, mode="full", method="fft") / len(x)
    lags = signal.correlation_lags(len(x), len(y))
    keep = np.abs(lags) <= window
    return lags[keep][np.argmax(corr[keep])] * dt_s / 60.0


def inferred_temperature(res):
    # T = T_cold + shift / slope for every cell.
    t_cold = res["electrical"][int(res["t_cold"])]
    return t_cold + res["shift"] / res["slope"]
