from pathlib import Path
import time
import warnings

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

N_FREQ = 502                             # samples per spectrum
N_FFT = next_fast_len(2 * N_FREQ - 1)    # 1024: keeps the FFT correlation linear
MAX_SHIFT = 75                           # search lags in [-75, +75] bins (Task 1 window)
CACHE = "results/shift.npz"              # cached shift, r_peak and boundary flag
MIN_USABLE_PER_TIME = 50                 # minimum usable positions per instant
R_MIN = 0.3                              # minimum peak correlation for a usable estimate

def estimate_shift_block(spec: np.ndarray, ref: np.ndarray, max_shift: int = MAX_SHIFT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    spec = np.asarray(spec, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    # Remove each spectrum's mean so the correlation is a Pearson r.
    spec = spec - spec.mean(axis=1, keepdims=True)
    ref = ref - ref.mean()

    norm_spec = np.linalg.norm(spec, axis=1)
    norm_ref = np.linalg.norm(ref)

    n_times = spec.shape[0]
    if norm_ref == 0:
        # A flat reference has no defined correlation.
        nan = np.full(n_times, np.nan, dtype=np.float32)
        return nan, nan.copy(), nan.copy(), np.zeros(n_times, dtype=bool)

    # Cross-correlation via FFT: irfft(FFT(spec) * conj(FFT(ref))).
    # N_FFT >= 2*n_freq-1 avoids wrap-around between neighbouring spectra.
    spec_fft = rfft(spec, n=N_FFT, axis=1)
    ref_fft = rfft(ref, n=N_FFT)
    corr = irfft(spec_fft * np.conj(ref_fft), n=N_FFT, axis=1)

    # Dividing by the norms turns the raw overlap into a Pearson correlation.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = corr / (norm_spec[:, None] * norm_ref)

    # In the circular output, negative lags sit at the end of the array.
    # Keep lag 0, positive 1..max_shift, and negative -max_shift..-1.
    lag_cols = np.r_[0 : max_shift + 1, N_FFT - max_shift : N_FFT]
    lag_values = np.r_[0 : max_shift + 1, -max_shift : 0].astype(np.int16)
    window = corr[:, lag_cols]

    # Best lag and its correlation for every instant.
    best = np.argmax(window, axis=1)
    shift = lag_values[best].astype(np.float32)
    r_peak = window[np.arange(n_times), best].astype(np.float32)
    r_zero = corr[:, 0].astype(np.float32)
    at_limit = np.abs(shift) >= (max_shift - 0.5)

    # A spectrum with zero variance has no defined correlation.
    bad = norm_spec == 0
    shift[bad] = np.nan
    r_peak[bad] = np.nan
    r_zero[bad] = np.nan
    at_limit[bad] = False

    return shift, r_peak, r_zero, at_limit

# ----------------------------------------------------------------- load / prepare
def load_results(cache=CACHE):
    """Load the cache and derive the quantities shared by all later stages."""
    res = dict(np.load(cache))

    # Keep only estimates with a strong enough peak and not pinned at the edge.
    res["usable"] = (res["r_peak"] >= R_MIN) & ~res["at_limit"]
    masked = np.where(res["usable"], res["shift"], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # One median shift per instant, ignoring NaN positions.
        res["shift_med"] = np.nanmedian(masked, axis=1)
    res["n_usable"] = res["usable"].sum(axis=1)
    # Do not use instants with too few valid positions.
    res["shift_med"][res["n_usable"] < MIN_USABLE_PER_TIME] = np.nan

    # Global sensitivity (bins/°C): good-zone median shift vs electrical sensor.
    ok = np.isfinite(res["shift_med"]) & np.isfinite(res["electrical"])
    res["slope"], _ = np.polyfit(res["electrical"][ok], res["shift_med"][ok], 1)
    return res


def compute_shifts(tp, tt, ee, cache, good, block=25):
    """Compute shift(t, z) from the trace cube and save the cache."""
    t0 = time.time()
    a, b = good

    # The cold instant is the reference for the whole task.
    t_cold, t_warm = int(np.nanargmin(ee)), int(np.nanargmax(ee))

    n_t, n_p = tp.shape[1], b - a + 1
    # Reference: cold spectrum of every good-zone position, (n_freq, n_pos).
    ref = np.asarray(tp[:, t_cold, a:b + 1], dtype=np.float64)

    # Output matrices: one row per instant, one column per position.
    shift = np.full((n_t, n_p), np.nan, np.float32)
    r_peak = np.full_like(shift, np.nan)
    at_limit = np.zeros((n_t, n_p), bool)

    for s in range(0, n_p, block):
        e = min(s + block, n_p)
        # Slice on the position axis, not fancy indexing: much faster in HDF5.
        blk = np.asarray(tp[:, :, a + s:a + e], dtype=np.float32)
        for k in range(e - s):
            # blk[:, :, k].T -> (n_time, n_freq); ref[:, s+k] -> (n_freq,).
            sft, rpk, _, lim = estimate_shift_block(blk[:, :, k].T, ref[:, s + k])
            shift[:, s + k] = sft
            r_peak[:, s + k] = rpk
            at_limit[:, s + k] = lim
        print(f"  {e:3d}/{n_p} positions", flush=True)

    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    # The cache contains the matrix, its axes, and the instants used as reference.
    np.savez_compressed(
        cache, shift=shift, r_peak=r_peak, at_limit=at_limit,
        times=tt, electrical=ee, position_m=(380 + np.arange(a, b + 1)).astype(np.float32),
        t_cold=np.int32(t_cold), t_warm=np.int32(t_warm),
    )
    print(f"computed in {(time.time() - t0) / 60:.1f} min -> {cache}")