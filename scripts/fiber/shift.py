from pathlib import Path
import time
import warnings

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from config import BLOCK, CACHE, GOOD, MAX_SHIFT, MIN_USABLE_PER_TIME, POS_START, R_MIN


def estimate_shift_block(
    spec: np.ndarray, ref: np.ndarray, max_shift: int = MAX_SHIFT
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Estimate one lag and its Pearson r per instant for a block of positions.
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
    # n_fft >= 2*n_freq-1 avoids wrap-around between neighbouring spectra.
    n_fft = next_fast_len(2 * spec.shape[1] - 1)
    spec_fft = rfft(spec, n=n_fft, axis=1)
    ref_fft = rfft(ref, n=n_fft)
    corr = irfft(spec_fft * np.conj(ref_fft), n=n_fft, axis=1)

    # Dividing by the norms turns the raw overlap into a Pearson correlation.
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = corr / (norm_spec[:, None] * norm_ref)

    # In the circular output, negative lags sit at the end of the array.
    # Keep lag 0, positive 1..max_shift, and negative -max_shift..-1.
    lag_cols = np.r_[0 : max_shift + 1, n_fft - max_shift : n_fft]
    lag_values = np.r_[0 : max_shift + 1, -max_shift:0].astype(np.int16)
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

def prepare_results(res):
    # Derive the quantities shared by the good-zone stages.
    # Work on a copy so the cached arrays are not modified.
    res = dict(res)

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

    # Global sensitivity (bins/ºC): good-zone median shift vs electrical sensor.
    ok = np.isfinite(res["shift_med"]) & np.isfinite(res["electrical"])
    res["slope"], _ = np.polyfit(res["electrical"][ok], res["shift_med"][ok], 1)
    return res


def load_results(cache=CACHE):
    # Load the good-zone cache and derive the shared quantities.
    return prepare_results(dict(np.load(cache)))


def load_full(cache):
    # Load the full-fiber cache without collapsing it to a median shift.
    return dict(np.load(cache))


def subset_good(res):
    # Keep only the good-zone columns of a full-fiber result.
    good = res["good"]
    out = dict(res)
    for key in ("shift", "r_peak", "at_limit"):
        out[key] = res[key][:, good]
    out["position_m"] = res["position_m"][good]
    out["valid_indices"] = res["valid_indices"][good]
    out.pop("good", None)
    return out


def _ranges(mask):
    # Return the contiguous True runs as [(start, end), ...].
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _compute(tp, tt, ee, cache, ranges, block, **extra):
    # Compute shift(t, z) for contiguous position ranges and save the cache.
    t0 = time.time()
    t_cold, t_warm = int(np.nanargmin(ee)), int(np.nanargmax(ee))
    # Flatten the contiguous ranges into one position index vector.
    positions = (
        np.concatenate([np.arange(a, b + 1) for a, b in ranges]).astype(np.int32)
        if ranges
        else np.array([], dtype=np.int32)
    )
    n_t, n_p = tp.shape[1], positions.size

    # Output matrices: one row per instant, one column per position.
    shift = np.full((n_t, n_p), np.nan, np.float32)
    r_peak = np.full_like(shift, np.nan)
    at_limit = np.zeros((n_t, n_p), bool)

    col = 0
    for a, b in ranges:
        # Reference: cold spectrum of every position in this range.
        ref = np.asarray(tp[:, t_cold, a : b + 1], dtype=np.float64)
        for s in range(a, b + 1, block):
            e = min(s + block, b + 1)
            # Slice on the position axis, not fancy indexing: much faster in HDF5.
            blk = np.asarray(tp[:, :, s:e], dtype=np.float32)
            for k in range(e - s):
                # blk[:, :, k].T -> (n_time, n_freq); ref[:, s-a+k] -> (n_freq,).
                sft, rpk, _, lim = estimate_shift_block(
                    blk[:, :, k].T, ref[:, s - a + k]
                )
                shift[:, col + k] = sft
                r_peak[:, col + k] = rpk
                at_limit[:, col + k] = lim
            col += e - s
            print(f"  {col:4d}/{n_p} positions", flush=True)

    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    # The cache contains the matrix, its axes, and the instants used as reference.
    np.savez_compressed(
        cache,
        shift=shift,
        r_peak=r_peak,
        at_limit=at_limit,
        times=tt,
        electrical=ee,
        position_m=(POS_START + positions).astype(np.float32),
        valid_indices=positions,
        t_cold=np.int32(t_cold),
        t_warm=np.int32(t_warm),
        **extra,
    )
    print(f"computed in {(time.time() - t0) / 60:.1f} min -> {cache}")


def compute_shifts(tp, tt, ee, cache, good, block=BLOCK):
    # Compute shift(t, z) for the good zone and save the cache.
    a, b = good
    _compute(tp, tt, ee, cache, [(a, b)], block)


def compute_shifts_full(tp, tt, ee, cache, block=BLOCK):
    # Compute shift(t, z) for every position valid at the cold reference.
    t_cold = int(np.nanargmin(ee))
    # Same validity rule as Task 1: constant or saturated at the cold instant.
    vec = np.asarray(tp[:, t_cold, :], dtype=np.float32)
    is_const = vec.std(axis=0) == 0
    is_sat = (vec >= vec.max()).mean(axis=0) > 0.99
    valid = ~(is_const | is_sat)

    ranges = _ranges(valid)
    saved = (
        np.concatenate([np.arange(a, b + 1) for a, b in ranges])
        if ranges
        else np.array([], dtype=int)
    )
    # Store the good-zone mask with the cache so it can be subset later.
    good = (saved >= GOOD[0]) & (saved <= GOOD[1])
    print(f"  valid positions: {valid.sum()} of {valid.size} | good: {good.sum()}")
    _compute(tp, tt, ee, cache, ranges, block, good=good)
