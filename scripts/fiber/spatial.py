import numpy as np
from scipy.stats import pearsonr

from common import cross_lag


def stage_spatial(res):
    shift, usable, ee, pos_m = (
        res["shift"],
        res["usable"],
        res["electrical"],
        res["position_m"],
    )
    dt_s = float(np.median(np.diff(res["times"])))
    n = shift.shape[1]
    # Per-position fit arrays; NaN where a position has too few usable instants.
    slope, rho, lag = (np.full(n, np.nan) for _ in range(3))
    # Per-position response: slope (bins/°C), Pearson r and lag (min).
    for j in range(n):
        ok = usable[:, j]
        # Skip positions with too few usable instants or a constant sensor.
        if ok.sum() < 200 or np.ptp(ee[ok]) == 0:
            continue
        # Linear fit of shift against the sensor, plus its Pearson r.
        slope[j] = np.polyfit(ee[ok], shift[ok, j], 1)[0]
        rho[j] = pearsonr(ee[ok], shift[ok, j])[0]
        lag[j] = cross_lag(np.where(ok, shift[:, j], np.nan), ee, dt_s)

    # Summary over all positions.
    print(
        f"sensitivity: median {np.nanmedian(slope):.2f} bins/°C "
        f"| 5-95%: {np.nanpercentile(slope, 5):.2f}..{np.nanpercentile(slope, 95):.2f}"
    )
    print("\nPer 50 m block: median sensitivity | median r | median lag | n")
    # Median over each 50 m block; the last block may be shorter.
    for lo in range(int(pos_m[0]), int(pos_m[-1]) + 1, 50):
        m = (pos_m >= lo) & (pos_m < lo + 50)
        if m.any():
            print(
                f"  {lo:4d}-{min(lo + 49, int(pos_m[-1])):4d} m: {np.nanmedian(slope[m]):+6.2f} | "
                f"{np.nanmedian(rho[m]):.3f} | {np.nanmedian(lag[m]):+6.0f} | {int(m.sum())}"
            )

    return {"slope": slope, "rho": rho, "lag": lag}