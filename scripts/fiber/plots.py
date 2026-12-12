import matplotlib.dates as mdates

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import SMOOTH_POS, R_MIN
from common import inferred_temperature


def temperature_map(res):
    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    pos, ee = res["position_m"], res["electrical"]
    t_num = mdates.date2num(dates)
    i_cold, i_warm = int(res["t_cold"]), int(res["t_warm"])
    t_cold, t_warm = t_num[i_cold], t_num[i_warm]

    # Convert every shift to an inferred temperature, then smooth only along
    # position so the horizontal striping is easier to read. All estimates are
    # shown; the medians still use only r >= R_MIN and non-boundary lags.
    T_map = inferred_temperature(res)
    T_plot = (
        pd.DataFrame(T_map.T)
        .rolling(SMOOTH_POS, center=True, min_periods=2)
        .median()
        .to_numpy()
        .T
    )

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
        loc="left",
        fontsize=8.5,
        fontstyle="italic",
    )

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    im = ax_m.imshow(
        T_plot.T,
        aspect="auto",
        origin="lower",
        extent=[t_num[0], t_num[-1], pos[0] - 0.5, pos[-1] + 0.5],
        cmap=cmap,
        vmin=T_MIN,
        vmax=T_MAX,
        interpolation="nearest",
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
    ax_t.text(
        t_cold, y_text, " cold ref", ha="right", va="top", fontsize=8, color="0.25"
    )
    ax_t.text(
        t_warm, y_text, " warm peak", ha="left", va="top", fontsize=8, color="0.25"
    )
    fig.suptitle(
        "Inferred temperature along the good zone", fontsize=13, fontweight="bold"
    )
    fig.savefig("figures/temperature_map.png", dpi=300, bbox_inches="tight")



def plot_spatial(res, sp, window=50):
    """Sensibilidade, correlação e lag por posição."""
    pos = res["position_m"]
    panels = [("slope", "Sensibilidade (bins/°C)"),
              ("rho", "Pearson r com o sensor"),
              ("lag", "Lag (min)")]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for ax, (key, label) in zip(axes, panels):
        y = sp[key]
        ax.plot(pos, y, lw=0.5, color="0.65", label="por posição")
        med = pd.Series(y).rolling(window, center=True, min_periods=10).median()
        ax.plot(pos, med, lw=1.6, color="C0", label=f"mediana móvel ({window} m)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].axhline(res["slope"], color="k", ls="--", lw=0.8, label="slope global")
    axes[0].legend(ncol=3, fontsize=8)
    axes[2].set_xlabel("Posição (m)")
    fig.suptitle("Resposta espacial da fibra ao sensor", fontsize=13, fontweight="bold")
    fig.savefig("figures/task2_spatial.png", dpi=300, bbox_inches="tight")