import numpy as np


def stage_overview(res):
    usable, n_usable = res["usable"], res["n_usable"]

    # Fração de todas as estimativas posição-tempo que passam r >= R_MIN e não estão no limite.
    print(f"usable estimates: {usable.mean():.1%} of position-time pairs")

    # Por instante: quantas posições têm uma estimativa utilizável.
    print(
        f"usable positions per instant: median {np.median(n_usable):.0f} of {usable.shape[1]} "
        f"| min {n_usable.min()} | max {n_usable.max()}"
    )

    # Fração de estimativas fixadas em +/-MAX_SHIFT (censuradas, não medidas).
    print(f"at-limit fraction: {res['at_limit'].mean():.2%}")
