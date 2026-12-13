from matplotlib import pyplot as plt
import numpy as np  # operações numéricas sobre arrays
from scipy import signal

from config import DISPLAY_SHIFT, MAX_SHIFT, POS_START, ZONES


def spectral_shift(cold, warm, max_shift=MAX_SHIFT):
    # Devolver (shift em bins, r no melhor shift, r no shift zero).
    # Subtrair a média a cada espectro e normalizar pelas normas para que o pico seja um r de Pearson.

    x, y = cold - cold.mean(), warm - warm.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm == 0:
        return np.nan, np.nan, np.nan
    corr = signal.correlate(y, x, mode="full", method="fft") / norm
    lags = signal.correlation_lags(len(y), len(x))
    keep = np.abs(lags) <= max_shift
    corr, lags = corr[keep], lags[keep]
    i = corr.argmax()
    return lags[i], corr[i], corr[lags == 0][0]


def axis_frequency(tp, ee, is_valid):
    t_cold = int(np.nanargmin(ee))  # instante frio
    t_warm = int(np.nanargmax(ee))  # instante quente
    cold = tp[:, t_cold, :].astype(np.float64)  # (eixo 0, eixo 2)
    warm = tp[:, t_warm, :].astype(np.float64)
    n_positions = cold.shape[1]

    pos = np.where(is_valid)[0]  # apenas posições de confiança
    res = np.array([spectral_shift(cold[:, p], warm[:, p]) for p in pos])
    shift, r_best, r_zero = res.T

    # Controlo: espectro frio de p contra o espectro quente de outra posição,
    # 50 posições válidas à frente.
    ctrl = np.array(
        [
            spectral_shift(cold[:, p], warm[:, pos[(i + 50) % len(pos)]])[1]
            for i, p in enumerate(pos)
        ]
    )

    x_m = POS_START + pos

    # Resumir cada zona; métricas em linhas para os nomes caberem sem abreviaturas.
    zones = []
    for name, label in (
        ("380-419", "near field"),
        ("522-1024", "good zone"),
        ("1025-2263", "far field"),
    ):
        lo, hi = ZONES[name]
        zones.append((f"{name} m", label, POS_START + lo, POS_START + hi))

    # Agregar cada zona: shift mediano, concordância, correlações e fração no limite.
    stats = []
    for name, label, lo, hi in zones:
        m = (x_m >= lo) & (x_m <= hi)
        if not m.any():
            continue
        s, rr, cc = shift[m], r_best[m], ctrl[m]
        med = np.nanmedian(s)
        stats.append(
            {
                "name": name,
                "label": label,
                "n": int(m.sum()),
                "shift": med,
                "within5": np.nanmean(np.abs(s - med) <= 5),
                "within10": np.nanmean(np.abs(s - med) <= 10),
                "r_best": np.nanmedian(rr),
                "r_zero": np.nanmedian(r_zero[m]),
                "r_ctrl": np.nanmedian(cc),
                "pinned": np.nanmean(np.abs(np.abs(s) - MAX_SHIFT) <= 0.5),
            }
        )

    if stats:
        col = 13
        print(
            "\nCold -> warm spectral shift (positive = warm spectrum moved to higher bins)\n"
        )
        print(f"{'':29s}" + "".join(f"{z['name']:>{col}s}" for z in stats))
        print(f"{'':29s}" + "".join(f"{z['label']:>{col}s}" for z in stats))
        print()
        rows = [
            ("Valid positions", "n", "13d"),
            ("Median shift (bins)", "shift", "+13.1f"),
            ("Positions within +/-5 bins*", "within5", "13.1%"),
            ("Positions within +/-10 bins*", "within10", "13.1%"),
            ("Correlation at best shift", "r_best", "13.3f"),
            ("Correlation at zero shift", "r_zero", "+13.3f"),
            ("Control (wrong position)**", "r_ctrl", "13.3f"),
            (f"Pinned at +/-{MAX_SHIFT} bins***", "pinned", "13.1%"),
        ]
        for text, key, spec in rows:
            values = "".join(f"{z[key]:>{spec}}" for z in stats)
            print(f"{text:29s}{values}")

        print(
            '\n*   "Within" = distance to the zone median shift, not detection accuracy.'
        )
        print(
            '**  "Control" = cold spectrum of a position vs the warm spectrum 50 positions ahead.'
        )
        print(
            f'*** "Pinned" = best lag on the +/-{MAX_SHIFT} search edge (true shift may lie outside).'
        )

    # FIGURA
    n = cold.shape[0]
    lags_all = signal.correlation_lags(n, n)
    keep = np.abs(lags_all) <= DISPLAY_SHIFT
    lags = lags_all[keep]

    # Correlacionar cada espectro frio válido com o seu próprio espectro quente na grelha de visualização.
    C = np.full((len(pos), len(lags)), np.nan)
    for k, p in enumerate(pos):
        x = cold[:, p] - cold[:, p].mean()
        y = warm[:, p] - warm[:, p].mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm == 0:
            continue
        corr = signal.correlate(y, x, mode="full", method="fft") / norm
        C[k] = corr[keep]

    # grelha completa para o heatmap: NaN onde a posição é inválida
    C_full = np.full((cold.shape[1], len(lags)), np.nan)
    C_full[pos] = C
    x_full = POS_START + np.arange(cold.shape[1])

    # A procura do pico está limitada a +/-75 bins; o heatmap continua a mostrar +/-200.
    search = np.abs(lags) <= MAX_SHIFT
    lag_best = lags[search][np.nanargmax(C[:, search], axis=1)]
    r_peak = np.nanmax(C[:, search], axis=1)

    # Linha de cume com NaN: cortada no bloco inválido e onde r é baixo.
    lag_line = np.full(n_positions, np.nan)
    lag_line[pos] = np.where(r_peak >= 0.25, lag_best, np.nan)

    # FIGURA
    fig2, ax3 = plt.subplots(figsize=(12, 5.5), layout="constrained")
    fig2.suptitle("Cold-warm cross-correlation surface", fontsize=13, fontweight="bold")
    invalid_lo, invalid_hi = ZONES["420-521"]
    good_lo, good_hi = ZONES["522-1024"]
    far_lo, _ = ZONES["1025-2263"]

    # A banda cinzenta marca as posições inválidas no instante frio.
    ax3.axvspan(
        POS_START + invalid_lo - 0.5,
        POS_START + invalid_hi + 0.5,
        color="0.75",
        zorder=0,
        label=f"invalid at cold ({POS_START + invalid_lo}-{POS_START + invalid_hi} m)",
    )

    # A cor codifica o r de Pearson em cada posição e lag.
    mesh = ax3.pcolormesh(
        x_full,
        lags,
        C_full.T,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=0.5,
        zorder=1,
    )
    ax3.plot(x_full, lag_line, color="w", lw=0.8, zorder=2, label="ridge (r ≥ 0.25)")

    # Lag zero significa ausência de shift espectral.
    ax3.axhline(0, color="w", ls=":", lw=0.7, zorder=2)

    # Fronteiras das zonas.
    ax3.axvline(POS_START + good_lo, color="w", ls="--", lw=0.7, zorder=2)
    ax3.axvline(POS_START + good_hi + 0.5, color="w", ls="--", lw=0.7, zorder=2)
    ax3.text(
        POS_START + good_lo + 5,
        -194,
        f"good zone ({POS_START + good_lo}-{POS_START + good_hi} m)",
        color="w",
        fontsize=7,
    )
    ax3.text(
        POS_START + far_lo + 5,
        -194,
        f"lower confidence ({POS_START + far_lo}-{POS_START + ZONES['1025-2263'][1]} m)",
        color="w",
        fontsize=7,
    )
    ax3.set_xlim(POS_START, POS_START + n_positions - 1)
    ax3.set_ylim(-DISPLAY_SHIFT, DISPLAY_SHIFT)
    ax3.set_xlabel("Position along fibre (m)")
    ax3.set_ylabel("Lag (bins)")
    ax3.legend(loc="upper right", fontsize=7, framealpha=0.9)

    fig2.colorbar(mesh, ax=ax3, label="Pearson r")
    fig2.savefig("figures/axis_frequency_heatmap.png", dpi=300, bbox_inches="tight")
    plt.show()

    return pos, res
