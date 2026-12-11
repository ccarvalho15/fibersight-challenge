from matplotlib import pyplot as plt
import numpy as np  # for numerical operations on arrays
from scipy import signal

# variables
POS_START = 380
ZONES = {
    "380-420":  (0, 40),
    "420-521":  (40, 142),
    "521-950":  (142, 570),
    "950-2263": (570, 1884),
}
MAX_SHIFT = 75
DISPLAY_SHIFT = 200

def spectral_shift(cold, warm, max_shift=MAX_SHIFT):
    """Return (shift in bins, r at best shift, r at zero shift)."""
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
    t_cold = int(np.nanargmin(ee))  # cold instant
    t_warm = int(np.nanargmax(ee))  # warm instant
    cold = tp[:, t_cold, :].astype(np.float64)  # (axis 0, axis 2)
    warm = tp[:, t_warm, :].astype(np.float64)
    n_positions = cold.shape[1]

    pos = np.where(is_valid)[0] # trusted positions only
    res = np.array([spectral_shift(cold[:, p], warm[:, p]) for p in pos])
    shift, r_best, r_zero = res.T

    # Control: cold spectrum of p against the warm spectrum of ANOTHER position
    ctrl = np.array([spectral_shift(cold[:, p], warm[:, pos[(i + 50) % len(pos)]])[1]
                     for i, p in enumerate(pos)])

    print(f"median shift   : {np.nanmedian(shift):.0f} bins")
    print(f"r without shift: {np.nanmedian(r_zero):.3f}")
    print(f"r with shift   : {np.nanmedian(r_best):.3f}")
    print(f"r control      : {np.nanmedian(ctrl):.3f}")

    x_m = POS_START + pos
    print("\nPer zone:  n | median shift | ±5 | ±10 | median r | r>0.3 | at limit | r control")
    for name, lo, hi in [("380–419", 380, 419),
                         ("522–1024", 522, 1024),
                         ("1025–2263", 1025, 2263)]:
        m = (x_m >= lo) & (x_m <= hi)
        if not m.any():
            continue
        s, rr, cc = shift[m], r_best[m], ctrl[m]
        med = np.nanmedian(s)
        print(f"  {name:10s} {m.sum():4d} | {med:+7.1f} | "
              f"{np.nanmean(np.abs(s - med) <= 5):6.1%} | "
              f"{np.nanmean(np.abs(s - med) <= 10):6.1%} | "
              f"{np.nanmedian(rr):.3f} | {np.nanmean(rr > 0.3):5.1%} | "
              f"{np.nanmean(np.abs(np.abs(s) - MAX_SHIFT) <= 0.5):5.1%} | "
              f"{np.nanmedian(cc):.3f}")

    
    # FIGURE
    n = cold.shape[0]
    lags_all = signal.correlation_lags(n, n)
    keep = np.abs(lags_all) <= DISPLAY_SHIFT
    lags = lags_all[keep]

    C = np.full((len(pos), len(lags)), np.nan)
    for k, p in enumerate(pos):
        x = cold[:, p] - cold[:, p].mean()
        y = warm[:, p] - warm[:, p].mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm == 0:
            continue
        corr = signal.correlate(y, x, mode="full", method="fft") / norm
        C[k] = corr[keep]

    # full grid for the heatmap: NaN where the position is invalid
    C_full = np.full((cold.shape[1], len(lags)), np.nan)
    C_full[pos] = C
    x_full = POS_START + np.arange(cold.shape[1])
    x_valid = POS_START + pos

    # pico só dentro de ±75; o heatmap continua a mostrar ±200
    search = np.abs(lags) <= MAX_SHIFT
    lag_best = lags[search][np.nanargmax(C[:, search], axis=1)]
    r_peak = np.nanmax(C[:, search], axis=1)

    # linha da crista com NaN: corta no bloco inválido e onde o r é baixo
    lag_line = np.full(n_positions, np.nan)
    lag_line[pos] = np.where(r_peak >= 0.25, lag_best, np.nan)

    # ---------------------------------------------------------------- figura 2: heatmap
    fig2, ax3 = plt.subplots(figsize=(12, 5.5), layout="constrained")
    fig2.suptitle("Cold->warm cross-correlation surface", fontsize=13, fontweight="bold")
    ax3.axvspan(419.5, 521.5, color="0.75", zorder=0,
                label="invalid at cold (420–521 m)")
    mesh = ax3.pcolormesh(x_full, lags, C_full.T, shading="auto",
                          cmap="viridis", vmin=0, vmax=0.5, zorder=1)
    ax3.plot(x_full, lag_line, color="w", lw=0.8, zorder=2,
             label="ridge (r ≥ 0.25)")
    ax3.axhline(0, color="w", ls=":", lw=0.7, zorder=2)
    # fronteiras das zonas
    ax3.axvline(522, color="w", ls="--", lw=0.7, zorder=2)
    ax3.axvline(1024.5, color="w", ls="--", lw=0.7, zorder=2)
    ax3.text(527, -194, "good zone (522-1024 m)", color="w", fontsize=7)
    ax3.text(1030, -194, "lower confidence (1025-2263 m)", color="w", fontsize=7)
    ax3.set_xlim(POS_START, POS_START + n_positions - 1)
    ax3.set_ylim(-DISPLAY_SHIFT, DISPLAY_SHIFT)
    ax3.set_xlabel("Position along fibre (m)")
    ax3.set_ylabel("Lag (bins)")
    ax3.legend(loc="upper right", fontsize=7, framealpha=0.9)

    fig2.colorbar(mesh, ax=ax3, label="Pearson r")
    fig2.savefig("figures/axis_frequency_heatmap.png", dpi=300,
                 bbox_inches="tight")
    plt.show()

    return pos, res
