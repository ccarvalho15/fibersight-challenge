from matplotlib import pyplot as plt
import numpy as np  # for numerical operations on arrays
from scipy.stats import pearsonr
from itertools import groupby

# variables
POS_START = 380
DIST_TEST = [1, 2, 5, 10, 20, 50, 100, 500]


def find_blocks(mask):
    """Return [(start, end), ...] for each run of consecutive True values."""
    blocks, i = [], 0
    for value, group in groupby(mask):
        n = len(list(group))
        if value:
            blocks.append((i, i + n - 1))
        i += n
    return blocks


def median_corr(data, lag):
    """Median correlation between positions `lag` points apart."""
    r, _ = pearsonr(data[:, :-lag], data[:, lag:], axis=0)
    return float(np.nanmedian(r))
    
    
def axis_position(tp, ee):
    idx = int(np.nanargmin(ee))  # minimum instant of electrical signal
    vec = tp[:, idx, :].astype(np.float32)  # (axis 0, axis 2)

    # Find saturated or constant positions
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

    # Largest continuous valid segment -> used to measure spatial correlation
    start, end = max(find_blocks(~is_invalid), key=lambda b: b[1] - b[0])
    print(f"Largest valid segment: {POS_START + start}-{POS_START + end} m")
    
    # remove the profile common to all positions
    seg = vec[:, start:end + 1]
    seg = seg - seg.mean(axis=1, keepdims=True)      

    # Correlation vs distance: if it drops fast, each point is independent
    lags = [d for d in DIST_TEST if d < seg.shape[1]]
    corr = [median_corr(seg, d) for d in lags]
    chance = median_corr(seg[:, np.random.default_rng(0).permutation(seg.shape[1])], 1)
    print("\nSpatial correlation (median):")
    for d, r in zip(lags, corr):
        print(f"  distance {d:4d} points: r = {r: .3f}")
    print(f"  chance reference (shuffled positions): r = {chance: .3f}")

    # Figure
    pos = POS_START + np.arange(len(is_valid))
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    a1.plot(pos, vec.mean(axis=0), lw=0.7)
    a1.set_title("Mean signal per position")
    a2.plot(pos, vec.std(axis=0), lw=0.7, color="tab:orange")
    a2.set_title("Spectral contrast (standard deviation)")
    a3.plot(pos, is_sat * 100, lw=0.7, color="tab:red")
    a3.set_title("% of saturated bins")
    for ax in (a1, a2, a3):
        ax.set_xlim(pos[0], pos[-1])
        ax.grid(alpha=0.3)
    a3.set_xlabel("Position (m)")

    plt.savefig("figures/axis_position_cold_instant.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    return is_valid