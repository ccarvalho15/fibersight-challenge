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
MAX_SHIFT = 200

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

    # Quality per window of 200 positions (shows where the signal degrades)
    print("\nPer 200 m window:  median shift | median r | % with r > 0.3")
    for a in range(0, len(pos), 200):
        s, r = shift[a:a + 200], r_best[a:a + 200]
        print(f"  {POS_START + pos[a]:5d} m: {np.nanmedian(s):6.0f} | {np.nanmedian(r):.3f} | {np.nanmean(r > 0.3):5.1%}")

    # Figure
    x_m = POS_START + pos
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    sc = a1.scatter(x_m, shift, c=r_best, s=7, cmap="viridis", vmin=0)
    a1.set_ylabel("Shift (bins)")
    a1.set_title("Cold -> warm shift along the fibre (colour = r)")
    fig.colorbar(sc, ax=a1, label="r")
    a2.plot(x_m, r_best, lw=0.8, label="r with shift")
    a2.plot(x_m, r_zero, lw=0.8, alpha=0.6, label="r without shift")
    a2.axhline(0.3, color="tab:red", ls="--", label="threshold 0.3")
    a2.set_xlabel("Position (m)")
    a2.set_ylabel("r")
    a2.legend()
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    
    plt.savefig("figures/axis_frequency.png", dpi=300, bbox_inches="tight")
    plt.show()

    return pos, res