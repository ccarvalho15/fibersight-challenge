from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import pearsonr
import matplotlib.dates as mdates

from config import LAG_WINDOW, MAX_SHIFT, R_MIN, SMOOTH_POS

def cross_lag(x, y, dt_s, window=LAG_WINDOW):
    """Return the lag of `x` against `y`, in minutes, within ±`window` samples.

    Positive lag means `x` follows `y`. NaNs in `x` are interpolated first so
    that missing estimates do not create artificial discontinuities.
    """
    x = pd.Series(x).interpolate(limit_direction="both").to_numpy()
    x = (x - x.mean()) / x.std()              # z-score: the peak becomes Pearson r
    y = (y - y.mean()) / y.std()
    corr = signal.correlate(x, y, mode="full", method="fft") / len(x)
    lags = signal.correlation_lags(len(x), len(y))
    keep = np.abs(lags) <= window
    return lags[keep][np.argmax(corr[keep])] * dt_s / 60.0


def stage_temperature(res):
    tt, ee, s = res["times"], res["electrical"], res["shift_med"]
    ok = np.isfinite(s) & np.isfinite(ee)
    # Pearson r of the good-zone median shift against the sensor.
    rho = pearsonr(s[ok], ee[ok])[0]
    # Cross-correlation lag; positive means the shift follows the sensor.
    lag_min = cross_lag(s, ee, float(np.median(np.diff(tt))))
    print(f"good-zone median shift vs electrical: r = {rho:.3f} | slope = {res['slope']:.2f} bins/°C "
          f"| lag = {lag_min:+.0f} min (+ = shift lags sensor) | n = {ok.sum()}")
    


def stage_map(res):
    """Print a short summary of the inferred-temperature map, one column per day."""
    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    day = np.array(dates.date)
    ee, shift = res["electrical"], res["shift"]
    ok = (res["r_peak"] >= R_MIN) & ~res["at_limit"]
    T_cold = ee[int(res["t_cold"])]
    T_map = T_cold + shift / res["slope"]

    # One column per day, at that day's sensor peak.
    cols = []
    for d in sorted(set(day)):
        idx = np.where(day == d)[0]
        cols.append((d.strftime("%d %b"), idx[np.argmax(ee[idx])]))

    pos = res["position_m"]
    print(f"Temperature inferred from the shift "
          f"(good zone, {pos[0]:.0f}-{pos[-1]:.0f} m)\n")
    print(f"{'':29s}" + "".join(f"{name:>13s}" for name, _ in cols))
    print()
    rows = [
        ("Sensor peak (°C)", lambda i: f"{ee[i]:.2f}"),
        ("Median shift at peak (bins)", lambda i: f"{np.median(shift[i][ok[i]]):+.1f}"),
        ("Median inferred at peak (°C)*", lambda i: f"{np.median(T_map[i][ok[i]]):.2f}"),
        ("Bias at peak (°C)**", lambda i: f"{np.median(T_map[i][ok[i]]) - ee[i]:+.2f}"),
        ("Usable at peak (%)**", lambda i: f"{ok[i].mean():.1%}"),
    ]
    for text, value in rows:
        print(f"{text:29s}" + "".join(f"{value(i):>13s}" for _, i in cols))

    print(f'\n*   Inferred T = T_cold + shift / slope; T_cold = {T_cold:.2f} °C at '
          f'{dates[int(res["t_cold"])]:%d %b %H:%M}, slope = {res["slope"]:.2f} bins/°C.')
    print(f'**  Bias = inferred - sensor; usable = r >= {R_MIN:.1f} and not pinned at '
          f'+/-{MAX_SHIFT} bins; the map shows all cells.')


def temperature_map(res):
    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    pos, ee = res["position_m"], res["electrical"]
    t_num = mdates.date2num(dates)
    i_cold, i_warm = int(res["t_cold"]), int(res["t_warm"])
    t_cold, t_warm = t_num[i_cold], t_num[i_warm]
    T_cold = ee[i_cold]

    # Convert every shift to an inferred temperature, then smooth only along
    # position so the horizontal striping is easier to read. All estimates are
    # shown; the medians still use only r >= R_MIN and non-boundary lags.
    T_map = T_cold + res["shift"] / res["slope"]
    T_plot = (pd.DataFrame(T_map.T)
              .rolling(SMOOTH_POS, center=True, min_periods=2)
              .median()
              .to_numpy().T)

    # Colour scale from the trustworthy estimates: the raw min/max are set by
    # shifts near the search limit and would wash out the physical signal.
    ok = (res["r_peak"] >= R_MIN) & ~res["at_limit"]
    v = T_map[ok]
    T_MIN = min(float(np.nanmin(ee)), float(np.nanpercentile(v, 0.1))) - 0.1
    T_MAX = max(float(np.nanmax(ee)), float(np.nanpercentile(v, 99.9))) + 0.1
    sensor_lo = float(np.nanmin(ee)) - 0.2
    sensor_hi = float(np.nanmax(ee)) + 0.2

    fig = plt.figure(figsize=(12, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 4.2], width_ratios=[1, 0.025])
    ax_t = fig.add_subplot(gs[0, 0])
    ax_m = fig.add_subplot(gs[1, 0], sharex=ax_t)
    cax = fig.add_subplot(gs[1, 1])

    ax_t.plot(t_num, ee, color="C1", lw=1.2)
    ax_t.set_ylabel("Sensor (°C)")
    ax_t.set_ylim(sensor_lo, sensor_hi)
    ax_t.tick_params(labelbottom=False)
    ax_t.set_title(
    "Electrical sensor: measured temperature used as independent reference",
    loc="left", fontsize=8.5, fontstyle="italic",
)

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    im = ax_m.imshow(
        T_plot.T, aspect="auto", origin="lower",
        extent=[t_num[0], t_num[-1], pos[0] - 0.5, pos[-1] + 0.5],
        cmap=cmap, vmin=T_MIN, vmax=T_MAX, interpolation="nearest",
    )
    ax_m.set_ylabel("Position (m)")
    ax_m.set_xlabel("Time (Europe/Lisbon)")
    ax_m.xaxis_date()
    ax_m.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Inferred temperature (°C)")

    for ax in (ax_t, ax_m):
        ax.axvline(t_cold, color="0.25", ls="--", lw=0.8, alpha=0.8)
        ax.axvline(t_warm, color="0.25", ls="--", lw=0.8, alpha=0.8)
    y_text = sensor_hi - 0.1
    ax_t.text(t_cold, y_text, " cold ref", ha="right", va="top", fontsize=8, color="0.25")
    ax_t.text(t_warm, y_text, " warm peak", ha="left", va="top", fontsize=8, color="0.25")
    fig.suptitle("Inferred temperature along the good zone", fontsize=13, fontweight="bold")
    fig.savefig("figures/temperature_map.png", dpi=300, bbox_inches="tight")
    plt.show()


