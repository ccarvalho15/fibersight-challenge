import numpy as np
import pandas as pd
from scipy import signal
from config import LAG_WINDOW


def title(text):
    print(f"\n{'=' * 55}\n{text}\n{'=' * 55}")


def cross_lag(x, y, dt_s, window=LAG_WINDOW):
    # Lag de x em relação a y, em minutos, dentro de +/- window amostras.
    # Positivo significa que x segue y. Os NaN em x são interpolados primeiro.
    x = pd.Series(x).interpolate(limit_direction="both").to_numpy()
    x = (x - x.mean()) / x.std()  # z-score: o pico passa a ser o r de Pearson
    y = (y - y.mean()) / y.std()
    corr = signal.correlate(x, y, mode="full", method="fft") / len(x)
    lags = signal.correlation_lags(len(x), len(y))
    keep = np.abs(lags) <= window
    return lags[keep][np.argmax(corr[keep])] * dt_s / 60.0


def inferred_temperature(res):
    # T = T_cold + shift / slope para cada célula.
    t_cold = res["electrical"][int(res["t_cold"])]
    return t_cold + res["shift"] / res["slope"]
