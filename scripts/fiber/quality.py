import numpy as np


def stage_overview(res):
    usable, n_usable = res["usable"], res["n_usable"]
    # Fraction of all position-time estimates that pass r >= R_MIN and are not at the edge.
    print(f"usable estimates: {usable.mean():.1%} of position-time pairs")
    # Per instant: how many positions have a usable estimate.
    print(
        f"usable positions per instant: median {np.median(n_usable):.0f} of {usable.shape[1]} "
        f"| min {n_usable.min()} | max {n_usable.max()}"
    )
    # Fraction of estimates pinned at +/-MAX_SHIFT (censored, not measured).
    print(f"at-limit fraction: {res['at_limit'].mean():.2%}")
