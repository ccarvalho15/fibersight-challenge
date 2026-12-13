import argparse
import sys

import h5py
import matplotlib.pyplot as plt

from config import BLOCK, CACHE, FULL_CACHE, GOOD, PATH
from common import title
from fiber.quality import stage_overview
from fiber.screen import stage_full
from fiber.sensor import stage_map, stage_temperature, temperature_map
from fiber.shift import (
    compute_shifts,
    compute_shifts_full,
    load_full,
    load_results,
    prepare_results,
    subset_good,
)
from fiber.spatial import stage_spatial


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Task 2: compute or load shift(t, z), then report."
    )
    ap.add_argument(
        "--recompute",
        action="store_true",
        help="recompute shift(t, z) from the HDF5; otherwise use the cache",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="screen every valid position; use with --recompute the first time (~5 min)",
    )
    args = ap.parse_args()

    # Full-fiber mode: compute or load every valid position, screen the bands,
    # then collapse the result to the good zone for Stages 2-5.
    if args.full:
        if args.recompute:
            title("STAGE 1 :: FULL-FIBER SHIFT(t, z)")
            with h5py.File(PATH, "r") as f:
                tp = f["Trace/POINTS_380:2264"]
                tt = f["Trace/Timestamps"][0, :]
                ee = f["Electrical/Electrical"][0, :]
                compute_shifts_full(tp, tt, ee, FULL_CACHE, BLOCK)
        else:
            title("STAGE 1 :: LOAD FULL-FIBER SHIFT(t, z)")
            if not FULL_CACHE.is_file():
                raise SystemExit(
                    f"missing {FULL_CACHE}; run with --full --recompute first"
                )

        res_full = load_full(FULL_CACHE)
        title("STAGE 1b :: FULL-FIBER SCREENING")
        stage_full(res_full)
        res = prepare_results(subset_good(res_full))
    else:
        # Default mode: only the good zone is computed or loaded.
        if args.recompute:
            title("STAGE 1 :: SHIFT(t, z) AGAINST THE COLD INSTANT")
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

    # Stages 2-5 all use the prepared good-zone matrices.
    title("STAGE 2 :: SHIFT OVER TIME AND POSITION")
    stage_overview(res)

    title("STAGE 3 :: SPATIAL RESPONSE")
    stage_spatial(res)

    title("STAGE 4 :: SHIFT VS ELECTRICAL SENSOR")
    stage_temperature(res)

    title("STAGE 5 :: TEMPERATURE MAP")
    stage_map(res)

    title("FIGURES")
    temperature_map(res)

    # Block here until the figure window is closed.
    plt.show()


if __name__ == "__main__":
    main()
