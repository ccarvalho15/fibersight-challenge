
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from config import MAX_SHIFT, R_MIN
from common import cross_lag, inferred_temperature


def stage_temperature(res):
    tt, ee, s = res["times"], res["electrical"], res["shift_med"]
    ok = np.isfinite(s) & np.isfinite(ee)
    # Pearson r of the good-zone median shift against the sensor.
    rho = pearsonr(s[ok], ee[ok])[0]
    # Cross-correlation lag; positive means the shift follows the sensor.
    lag_min = cross_lag(s, ee, float(np.median(np.diff(tt))))
    print(
        f"good-zone median shift vs electrical: r = {rho:.3f} | slope = {res['slope']:.2f} bins/°C "
        f"| lag = {lag_min:+.0f} min (+ = shift lags sensor) | n = {ok.sum()}"
    )


def stage_map(res):
    """Print a short summary of the inferred-temperature map, one column per day."""
    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    day = np.array(dates.date)
    ee, shift = res["electrical"], res["shift"]
    ok = res["usable"]
    T_cold = ee[int(res["t_cold"])]
    T_map = inferred_temperature(res)

    # One column per day, at that day's sensor peak.
    cols = []
    for d in sorted(set(day)):
        idx = np.where(day == d)[0]
        cols.append((d.strftime("%d %b"), idx[np.argmax(ee[idx])]))

    pos = res["position_m"]
    print(
        f"Temperature inferred from the shift "
        f"(good zone, {pos[0]:.0f}-{pos[-1]:.0f} m)\n"
    )
    print(f"{'':29s}" + "".join(f"{name:>13s}" for name, _ in cols))
    print()
    rows = [
        ("Sensor peak (°C)", lambda i: f"{ee[i]:.2f}"),
        ("Median shift at peak (bins)", lambda i: f"{np.median(shift[i][ok[i]]):+.1f}"),
        (
            "Median inferred at peak (°C)*",
            lambda i: f"{np.median(T_map[i][ok[i]]):.2f}",
        ),
        ("Bias at peak (°C)**", lambda i: f"{np.median(T_map[i][ok[i]]) - ee[i]:+.2f}"),
        ("Usable at peak (%)**", lambda i: f"{ok[i].mean():.1%}"),
    ]
    for text, value in rows:
        print(f"{text:29s}" + "".join(f"{value(i):>13s}" for _, i in cols))

    print(
        f"\n*   Inferred T = T_cold + shift / slope; T_cold = {T_cold:.2f} °C at "
        f'{dates[int(res["t_cold"])]:%d %b %H:%M}, slope = {res["slope"]:.2f} bins/°C.'
    )
    print(
        f"**  Bias = inferred - sensor; usable = r >= {R_MIN:.1f} and not pinned at "
        f"+/-{MAX_SHIFT} bins; the map shows all cells."
    )


