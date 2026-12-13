from matplotlib import pyplot as plt
import numpy as np  # operações numéricas sobre arrays
import pandas as pd
from scipy.stats import pearsonr
from itertools import groupby

from config import POS_START, ZONES

# variáveis
DIST_TEST = [1, 2, 5, 10, 20, 50, 100, 500]
WARM_EDGE = 502  # primeira posição válida a quente mas saturada a frio


def find_blocks(mask):
    # Devolver [(início, fim), ...] para cada sequência de valores True consecutivos.

    blocks, i = [], 0
    for value, group in groupby(mask):
        n = len(list(group))
        if value:
            blocks.append((i, i + n - 1))
        i += n
    return blocks


def median_corr(data, lag):
    # Correlação mediana entre posições separadas por `lag` pontos.

    r, _ = pearsonr(data[:, :-lag], data[:, lag:], axis=0)
    return float(np.nanmedian(r))


def axis_position(tp, ee, tt):
    idx = int(np.nanargmin(ee))  # instante de mínimo do sinal elétrico
    vec = tp[:, idx, :].astype(np.float32)  # (eixo 0, eixo 2)

    # Encontrar posições saturadas ou constantes.
    # Saturada significa que quase todos os bins de frequência estão no máximo global.
    is_const = vec.std(axis=0) == 0
    is_sat = (vec >= vec.max()).mean(axis=0) > 0.99
    is_invalid = is_const | is_sat
    is_valid = ~is_invalid

    print(
        "Position summary:\n"
        f"  dead:      {int(is_const.sum()):4d} | blocks: {find_blocks(is_const)}\n"
        f"  saturated: {int(is_sat.sum()):4d} | blocks: {find_blocks(is_sat)}\n"
        f"  valid:     {int(is_valid.sum()):4d} of {len(is_valid)}"
    )

    # Maior segmento válido contínuo -> usado para medir a correlação espacial
    start, end = max(find_blocks(~is_invalid), key=lambda b: b[1] - b[0])
    print(f"Largest valid segment: {POS_START + start}-{POS_START + end} m")

    # remover o perfil comum a todas as posições
    seg = vec[:, start : end + 1]
    seg = seg - seg.mean(axis=1, keepdims=True)

    # Correlação vs distância: se cair rapidamente, cada ponto é independente
    lags = [d for d in DIST_TEST if d < seg.shape[1]]
    corr = [median_corr(seg, d) for d in lags]

    # Referência com posições baralhadas para a mesma estatística.
    chance = median_corr(seg[:, np.random.default_rng(0).permutation(seg.shape[1])], 1)
    print("\nSpatial correlation (median):")
    for d, r in zip(lags, corr):
        print(f"  distance {d:4d} points: r = {r: .3f}")
    print(f"  chance reference (shuffled positions): r = {chance: .3f}")

    # Figura
    pos = POS_START + np.arange(len(is_valid))
    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True, layout="constrained"
    )
    fig.suptitle(
        "Axis 2 - Position: signal quality and invalid zones",
        fontsize=13,
        fontweight="bold",
    )
    t = (
        pd.to_datetime(tt[idx], unit="s", utc=True)
        .tz_convert("Europe/Lisbon")
        .strftime("%Y-%m-%d %H:%M")
    )
    fig.text(
        0.5, 0.965, f"Cold: {t} ({ee[idx]:.2f} ºC)", fontsize=10, ha="center", va="top"
    )
    a1.plot(pos, vec.mean(axis=0), lw=0.7)
    a1.set_ylabel("Mean level (a.u.)")
    a1.set_title("Mean over frequency", fontsize=8.5, loc="left", fontstyle="italic")

    a2.plot(pos, vec.std(axis=0), lw=0.7, color="tab:orange")
    a2.set_ylabel("Std over frequency (a.u.)")
    a2.set_title(
        f"Spectral contrast (std over {vec.shape[0]} frequency bins)",
        fontsize=8.5,
        loc="left",
        fontstyle="italic",
    )

    a3.plot(pos, (vec >= vec.max()).mean(axis=0) * 100, lw=0.7, color="tab:red")
    a3.set_ylabel("Fraction of bins at global max (%)")
    a3.set_title(
        "Saturation flag (> 99% of bins at global maximum)",
        fontsize=8.5,
        loc="left",
        fontstyle="italic",
    )

    # Sombreado e etiquetas das zonas usados nos três painéis.
    style = {
        "380-419": ("tab:orange", 0.10, "Low contrast, not used"),
        "420-521": ("tab:red", 0.15, "Invalid / saturated"),
        "522-1024": ("tab:green", 0.08, "Good zone"),
        "1025-2263": ("0.5", 0.08, "Lower confidence, far field"),
    }
    for name, (lo, hi) in ZONES.items():
        color, alpha, desc = style[name]
        for k, ax in enumerate((a1, a2, a3)):
            ax.axvspan(
                POS_START + lo,
                POS_START + hi,
                color=color,
                alpha=alpha,
                lw=0,
                label=desc if k == 0 else None,
            )

    a1.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)
    for ax in (a1, a2, a3):
        ax.set_xlim(pos[0], pos[-1])
        ax.grid(alpha=0.3)

    a3.set_xlabel("Position along fiber (m)")

    plt.savefig("figures/axis_position.png", dpi=300, bbox_inches="tight")
    plt.show()

    return is_valid
