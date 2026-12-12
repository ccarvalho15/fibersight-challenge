import warnings
import numpy as np
from scipy.stats import pearsonr
from config import MIN_USABLE_SCREEN, R_MIN, SCREEN_BANDS_M


def _median(values):
    """Median of the finite values, or NaN when there are none."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")


def stage_full(res):
    """Screen every valid position and compare each band with the sensor."""
    shift, r_peak = res["shift"], res["r_peak"]
    at_limit, pos, ee = res["at_limit"], res["position_m"], res["electrical"]
    usable = (r_peak >= R_MIN) & ~at_limit

    print("Full-fiber screening (usable = r >= 0.3 and not at the ±75 limit)\n")
    header = (
        f"{'Band (m)':12s} {'n':>5s} {'fit':>5s} {'usable':>8s} "
        f"{'r_peak':>8s} {'r(T)':>7s} {'±5':>7s} {'at-limit':>9s}"
    )
    print(header)
    print("-" * len(header))

    for name, lo, hi in SCREEN_BANDS_M:
        m = (pos >= lo) & (pos <= hi)
        if not m.any():
            continue
        u, s, r = usable[:, m], shift[:, m], r_peak[:, m]

        # Per-position response against the sensor. Positions with too few
        # usable instants, or no variation, are skipped.
        rT = []
        rows = []
        for j in range(u.shape[1]):
            ok = u[:, j]
            if (
                ok.sum() < MIN_USABLE_SCREEN
                or np.ptp(ee[ok]) == 0
                or np.ptp(s[ok, j]) == 0
            ):
                continue
            rT.append(pearsonr(ee[ok], s[ok, j])[0])

        # Consistency of the band at each instant: distance to its median.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(u, s, np.nan), axis=1)
        diff = np.abs(s - med[:, None]) <= 5
        within5 = float(np.mean(diff[u])) if u.any() else float("nan")
        rows.append(dict(name=name, usable=u.mean(), r_peak=_median(r[u]),
                 rT=_median(rT), within5=within5))
        print(
            f"{name:12s} {int(m.sum()):5d} {len(rT):5d} {u.mean():8.1%} "
            f"{_median(r[u]):8.3f} {_median(rT):7.3f} {within5:7.1%} "
            f"{at_limit[:, m].mean():9.2%}"
        )

    print(
        f"\nr(T) = median over positions of the per-position Pearson r between "
        f"shift(t) and the sensor; positions with fewer than {MIN_USABLE_SCREEN} "
        f"usable instants are skipped (see fit)."
    )
    print(
        "±5 = fraction of usable estimates within ±5 bins of the band median "
        "at the same instant; it measures internal consistency, not accuracy."
    )

    return rows