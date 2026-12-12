import argparse
import sys
from pathlib import Path
import h5py

from fiber.shift import compute_shifts, load_results
from fiber.quality import stage_overview
from fiber.spatial import stage_spatial
from fiber.sensor import stage_temperature, stage_map, fig_temperature_map


# ----------------------------------------------------------------- configuration
PATH = "data/challenge_main.hdf5" # input cube: (frequency, time, position)
CACHE = Path("results/shift.npz")  # cached shift, r_peak and boundary flag
GOOD = (142, 644) # good-zone index range (522-1024 m), from Task 1
BLOCK = 1


# ----------------------------------------------------------------- main
def title(text):
    print(f"\n{'=' * 55}\n{text}\n{'=' * 55}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Task 2: compute or load shift(t, z), then report."
    )
    ap.add_argument(
        "--recompute", action="store_true",
        help="recompute shift(t, z) from the HDF5 (~1.5 min); otherwise use the cache",
    )
    args = ap.parse_args()

    if args.recompute:
        title("STAGE 1 :: SHIFT(t, z) AGAINST THE COLD INSTANT")
        # The HDF5 is opened only here; compute_shifts receives open datasets.
        with h5py.File(PATH, "r") as f:
            tp = f["Trace/POINTS_380:2264"]
            tt = f["Trace/Timestamps"][0, :]
            ee = f["Electrical/Electrical"][0, :]
            compute_shifts(tp, tt, ee, CACHE, GOOD, BLOCK)
    else:
        title("STAGE 1 :: LOAD CACHED SHIFT(t, z)")
        if not CACHE.is_file():
            raise SystemExit(f"missing {CACHE}; run with --recompute first")

    res = load_results(CACHE)

    title("STAGE 2 :: SHIFT OVER TIME AND POSITION")
    stage_overview(res)
    title("STAGE 3 :: SPATIAL RESPONSE")
    stage_spatial(res)
    title("STAGE 4 :: SHIFT VS ELECTRICAL SENSOR")
    stage_temperature(res)

    title("STAGE 5 :: TEMPERATURE MAP")
    stage_map(res)
    fig_temperature_map(res)


if __name__ == "__main__":
    main()
