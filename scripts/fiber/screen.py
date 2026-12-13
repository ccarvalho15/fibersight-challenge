import warnings

import numpy as np
from scipy.stats import pearsonr

from config import MIN_USABLE_SCREEN, R_MIN, SCREEN_BANDS_M


def _median(values):
    # Mediana dos valores finitos, ou NaN quando não existem.

    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")


def _band_correlation(med, ee):
    # r de Pearson entre o shift mediano da banda e o sensor.

    ok = np.isfinite(med) & np.isfinite(ee)
    if ok.sum() < 2 or np.ptp(ee[ok]) == 0 or np.ptp(med[ok]) == 0:
        return float("nan")
    return float(pearsonr(ee[ok], med[ok])[0])


def stage_full(res):
    # Rastrear todas as posições válidas e comparar cada banda com o sensor.

    shift, r_peak = res["shift"], res["r_peak"]
    at_limit, pos, ee = res["at_limit"], res["position_m"], res["electrical"]
    usable = (r_peak >= R_MIN) & ~at_limit
    t_warm = int(res["t_warm"])

    print("Full-fiber screening (usable = r >= 0.3 and not at the +-75 limit)\n")
    header = (
        f"{'Band (m)':12s} {'n':>5s} {'fit':>5s} {'usable':>8s} {'warm':>7s} "
        f"{'warm shift':>11s} {'r_peak':>8s} {'r(T)pos':>8s} {'r(T)band':>9s} "
        f"{'+-5':>7s} {'at-limit':>9s}"
    )
    print(header)
    print("-" * len(header))

    for name, lo, hi in SCREEN_BANDS_M:
        m = (pos >= lo) & (pos <= hi)
        if not m.any():
            continue
        u, s, r = usable[:, m], shift[:, m], r_peak[:, m]

        # Instantâneo de usabilidade no pico quente, onde a máscara é mais restritiva.
        u_warm = u[t_warm]

        # Resposta por posição contra o sensor. Posições com poucos instantes
        # utilizáveis, ou sem variação, são ignoradas.
        rT = []
        for j in range(u.shape[1]):
            ok = u[:, j]
            if (
                ok.sum() < MIN_USABLE_SCREEN
                or np.ptp(ee[ok]) == 0
                or np.ptp(s[ok, j]) == 0
            ):
                continue
            rT.append(pearsonr(ee[ok], s[ok, j])[0])

        # Mediana da banda em cada instante. Ao contrário do r(T) por posição, usa um
        # suporte temporal comum, pelo que mostra quando a máscara está a censurar a banda.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(u, s, np.nan), axis=1)

        # Concordância com a mediana da banda no mesmo instante.
        diff = np.abs(s - med[:, None]) <= 5
        within5 = float(np.mean(diff[u])) if u.any() else float("nan")

        print(
            f"{name:12s} {int(m.sum()):5d} {len(rT):5d} {u.mean():8.1%} "
            f"{u_warm.mean():7.1%} {_median(s[t_warm][u_warm]):+11.1f} "
            f"{_median(r[u]):8.3f} {_median(rT):8.3f} "
            f"{_band_correlation(med, ee):9.3f} {within5:7.1%} "
            f"{at_limit[:, m].mean():9.2%}"
        )

    print(
        "\nwarm = fraction of positions usable at the warm peak; "
        "warm shift = median shift among those positions. "
        "r(T)pos = median per-position Pearson r against the sensor; "
        "r(T)band = Pearson r of the band-median shift against the sensor. "
        "They differ when usability is censored in time."
    )
    print(
        "+-5 = fraction of usable estimates within ±5 bins of the band median "
        "at the same instant; at-limit = fraction pinned at the +-75 edge."
    )
