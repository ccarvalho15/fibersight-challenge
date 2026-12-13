
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from config import MAX_SHIFT, R_MIN, SMOOTH_POS
from common import cross_lag, inferred_temperature
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

def stage_temperature(res):
    tt, ee, s = res["times"], res["electrical"], res["shift_med"]
    ok = np.isfinite(s) & np.isfinite(ee)

    # r de Pearson entre o shift mediano da boa zona e o sensor.
    rho = pearsonr(s[ok], ee[ok])[0]

    # Lag da correlação cruzada; positivo significa que o shift segue o sensor.
    lag_min = cross_lag(s, ee, float(np.median(np.diff(tt))))
    print(
        f"good-zone median shift vs electrical: r = {rho:.3f} | slope = {res['slope']:.2f} bins/ºC "
        f"| lag = {lag_min:+.0f} min (+ = shift lags sensor) | n = {ok.sum()}"
    )


def stage_map(res):
    # Imprimir um resumo do mapa de temperatura inferida, uma coluna por dia.

    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    day = np.array(dates.date)
    ee, shift = res["electrical"], res["shift"]
    ok = res["usable"]
    T_cold = ee[int(res["t_cold"])]
    T_map = inferred_temperature(res)

    # Uma coluna por dia, no pico do sensor desse dia.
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
        ("Sensor peak (ºC)", lambda i: f"{ee[i]:.2f}"),
        ("Median shift at peak (bins)", lambda i: f"{np.median(shift[i][ok[i]]):+.1f}"),
        (
            "Median inferred at peak (ºC)*",
            lambda i: f"{np.median(T_map[i][ok[i]]):.2f}",
        ),
        ("Bias at peak (ºC)**", lambda i: f"{np.median(T_map[i][ok[i]]) - ee[i]:+.2f}"),
        ("Usable at peak (%)**", lambda i: f"{ok[i].mean():.1%}"),
    ]
    for text, value in rows:
        print(f"{text:29s}" + "".join(f"{value(i):>13s}" for _, i in cols))

    print(
        f"\n*   Inferred T = T_cold + shift / slope; T_cold = {T_cold:.2f} ºC at "
        f'{dates[int(res["t_cold"])]:%d %b %H:%M}, slope = {res["slope"]:.2f} bins/ºC.'
    )
    print(
        f"**  Bias = inferred - sensor; usable = r >= {R_MIN:.1f} and not pinned at "
        f"+/-{MAX_SHIFT} bins; the map shows all cells."
    )




# Desenhar o mapa de temperatura inferida e guardá-lo em figures/temperature_map.png.
def temperature_map(res):
    dates = pd.to_datetime(res["times"], unit="s", utc=True).tz_convert("Europe/Lisbon")
    pos, ee = res["position_m"], res["electrical"]
    t_num = mdates.date2num(dates)
    i_cold, i_warm = int(res["t_cold"]), int(res["t_warm"])
    t_cold, t_warm = t_num[i_cold], t_num[i_warm]

    # Converter todos os shifts em temperatura inferida e suavizar apenas ao longo da
    # posição para facilitar a leitura das faixas horizontais. Todas as estimativas são
    # mostradas; as medianas continuam a usar apenas r >= R_MIN e lags fora do limite.
    T_map = inferred_temperature(res)

    # Suavização apenas para visualização; as estatísticas usam o mapa não suavizado.
    T_plot = (
        pd.DataFrame(T_map.T)
        .rolling(SMOOTH_POS, center=True, min_periods=2)
        .median()
        .to_numpy()
        .T
    )

    # Escala de cor a partir das estimativas fiáveis: o mínimo/máximo bruto é definido por
    # shifts perto do limite de procura e esbateria o sinal físico.
    ok = (res["r_peak"] >= R_MIN) & ~res["at_limit"]
    v = T_map[ok]
    T_MIN = min(float(np.nanmin(ee)), float(np.nanpercentile(v, 0.1))) - 0.1
    T_MAX = max(float(np.nanmax(ee)), float(np.nanpercentile(v, 99.9))) + 0.1
    sensor_lo = float(np.nanmin(ee)) - 0.2
    sensor_hi = float(np.nanmax(ee)) + 0.2

    # Painel superior: referência do sensor. Painel inferior: mapa de temperatura inferida.
    fig = plt.figure(figsize=(12, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 4.2], width_ratios=[1, 0.025])
    ax_t = fig.add_subplot(gs[0, 0])
    ax_m = fig.add_subplot(gs[1, 0], sharex=ax_t)
    cax = fig.add_subplot(gs[1, 1])

    ax_t.plot(t_num, ee, color="C1", lw=1.2)
    ax_t.set_ylabel("Sensor (ºC)")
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
    cbar.set_label("Inferred temperature (ºC)")

    # Marcar os instantes de referência frio e quente nos dois painéis.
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

