from pathlib import Path

PATH = Path("data/challenge_main.hdf5")  # input cube: (frequency, time, position)
CACHE = Path("results/shift.npz")  # cached shift, r_peak and boundary flag
FULL_CACHE = Path("results/shift_full.npz")  # cached shift for every valid position

POS_START = 380  # first position in the dataset name
ZONES = {
    "380-419": (0, 39),  # near field
    "420-521": (40, 141),  # invalid / saturated at cold
    "522-1024": (142, 644),  # good zone
    "1025-2263": (645, 1883),  # far field, low confidence
}
GOOD = ZONES["522-1024"]  # good-zone index range

MAX_SHIFT = 75  # search lags in [-75, +75] bins
DISPLAY_SHIFT = 200  # Task 1 heatmap display window
R_MIN = 0.3  # minimum peak correlation for a usable estimate
MIN_USABLE_PER_TIME = 50  # minimum usable positions per instant
MIN_USABLE_SCREEN = 50  # minimum usable instants for a per-position fit
LAG_WINDOW = 120  # max sensor lag searched, in samples

SMOOTH_POS = 9  # positions used to smooth the map for display
BLOCK = 25  # positions read per HDF5 block

# Full-fiber screening bands: zone name and position range in metres.
SCREEN_BANDS_M = [
    ("380-419", 380, 419),
    ("522-1024", 522, 1024),
    ("1025-1099", 1025, 1099),
    ("1100-1199", 1100, 1199),
    ("1200-2263", 1200, 2263),
]
