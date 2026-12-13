# FiberSight challenge

Analysis of a distributed fiber-sensing data cube (frequency $\times$ time $\times$ position) recorded over 48 hours, together with an electrical (temperature-like) sensor.

**Main result.** In the 522-1024 m zone the spectra shift by +36 bins between the coldest and warmest instants, and the shift follows the electrical sensor. Only this zone has a coherent response; the other bands are screened in [section 3.4](#34-differences-along-the-fiber) and are not used for temperature.

## 1. How to run

**Requirements:** Python 3.13 with `h5py`, `numpy`, `scipy`, `pandas` and `matplotlib`.

**Data:** place `challenge_main.hdf5` in `data/` (it is excluded by `.gitignore`).

**Commands** (from the repository root):

```
py -3 scripts/01_understand_data.py
py -3 scripts/02_what_fiber_doing.py --recompute        # first run: builds results
py -3 scripts/02_what_fiber_doing.py                    # later runs: uses the cache
py -3 scripts/02_what_fiber_doing.py --full --recompute # whole fiber: builds results
py -3 scripts/02_what_fiber_doing.py --full             # later runs: uses the full cache
```

| Script                   | Task   | What it does                                                                                                                                            |
| ------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_understand_data.py`  | Task 1 | Prints the file inventory and per-axis checks. Saves `axis_time.png`, `axis_position.png` and `axis_frequency_heatmap.png` in `figures/`.               |
| `02_what_fiber_doing.py` | Task 2 | Computes or loads the shift, prints stages 2 to 5 and saves `figures/temperature_map.png`. With `--full`, it screens every valid position (building or loading `results/shift_full.npz`) and then runs stages 2 to 5 on the good zone. |

**Layout**

```
data/       raw HDF5 file (not versioned)
scripts/    01_understand_data.py, 02_what_fiber_doing.py, config.py
            axis/ (Task 1 modules), fiber/ (Task 2 modules)
figures/    generated figures
results/    generated arrays (not versioned)
```

---

## 2. Task 1 - Understanding the data

### 2.1 File structure

The root group has **no attributes**, so the file provides no file-level metadata (units, sampling rate, start time, calibration, acquisition configuration). The only metadata is a `status` attribute on three of the four datasets.

| Dataset                 | Shape               | Dtype     | Chunks          | Compression | Status      | Content                                                                          |
| ----------------------- | ------------------- | --------- | --------------- | ----------- | ----------- | -------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `(1, 3041)`         | `float32` | `(1, 1024)`     | None        | None        | One value per instant; most likely temperature in °C <ins>(units inferred)</ins> |
| `Electrical/Timestamps` | `(1, 3041)`         | `float64` | `(1, 1024)`     | None        | `streaming` | One timestamp per instant                                                        |
| `Trace/POINTS_380:2264` | `(502, 3041, 1884)` | `float32` | `(16, 32, 157)` | None        | `completed` | 3-axis data cube (see [section 2.2](#22-axes-of-the-data-cube))                  |
| `Trace/Timestamps`      | `(1, 3041)`         | `float64` | `(1, 1024)`     | None        | `completed` | One timestamp per instant; same time base as `Electrical/Timestamps`             |

`Electrical/Timestamps` has status `streaming`, so the acquisition may still have been running when the file was written. The series is nevertheless complete: 3041 values, no NaNs, range from 18.57 to 25.43, consistent with °C. Its time base is identical to `Trace/Timestamps` ([section 2.2.2](#222-axis-1--time)).

The _corner_ is a small block read from the start of every dimension (up to 5 values per axis), a quick preview of values and layout.

| Dataset                 | First 5 elements                                                                         | Interpretation                                                                                |
| ----------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `22.45`, `22.45`, `22.49`, `22.66`, `22.35`                                              | Consistent with temperature in °C (<ins>inferred</ins>)                                       |
| `Trace/POINTS_380:2264` | `71.5`, `72.25`, `71.0`, `71.75`, `71.0`                                                 | Roughly constant level (~71) with small noise; units not stored. A corner, not representative |
| `*/Timestamps`          | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                                            |

The `Timestamps` values are `float64` numbers of the order of `1.79e9`, interpreted as Unix epoch time in **seconds**. They are converted with `pandas` and shown in `Europe/Lisbon` time (display only):

```python
import pandas as pd

if name.endswith("Timestamps"):
    flat = np.ravel(sample)
    dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon")
    print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())
```

| Sample | Unix epoch       | Datetime (Europe/Lisbon) |
| ------ | ---------------- | ------------------------ |
| 1      | `1.78968603e+09` | `2026-09-18 00:00:27`    |
| 2      | `1.78968608e+09` | `2026-09-18 00:01:24`    |
| 3      | `1.78968614e+09` | `2026-09-18 00:02:21`    |
| 4      | `1.78968620e+09` | `2026-09-18 00:03:18`    |
| 5      | `1.78968626e+09` | `2026-09-18 00:04:15`    |

---

### 2.2 Axes of the data cube

| Axis | Size | Meaning                                    | Status                                                                     |
| ---- | ---- | ------------------------------------------ | -------------------------------------------------------------------------- |
| 0    | 502  | Frequency (spectral bins)                  | Inferred by elimination; confirmed in the good zone ([section 2.2.1](#221-axis-0--frequency))        |
| 1    | 3041 | Time                                       | Verified: same length as both `Timestamps` vectors                         |
| 2    | 1884 | Position, 380-2263 m                       | Range verified from the dataset name; the 1 m step is inferred             |

#### 2.2.1 Axis 0 - Frequency

Each position has a 502-sample spectrum, and the spectrum shifts along this axis when the environment changes. To measure the shift, the warm spectrum of each position (2026-09-19 18:39, 25.43 °C) was correlated with its own cold spectrum (2026-09-19 07:15, 18.57 °C). The search window is $\pm$ 75 bins. A positive shift means the warm features sit at higher bins.

<p align="center">
    <img src="figures/axis_frequency_heatmap.png" alt="Cold-to-warm correlation surface; ridge at +36 bins in 522-1024 m" width="900" />
</p>
<p align="center"><em>Figure 1 — Cold-to-warm cross-correlation surface.</em></p>

**Result.** In 522-1024 m the median shift is **+36 bins**, and the positions agree with each other: 64% are within $\pm$ 5 bins of the median (by chance only 7.3% would be). Two controls support this:

- The correlation at zero shift is near zero (−0.010).
- Correlating a position with the warm spectrum of a *different* position gives 0.150, against 0.298 for the real peak.

So the match comes from each position's own spectral pattern moving, not from a general cold/warm resemblance.

The other zones do not give a usable shift:

- **Near field (380-419 m):** the spectrum is almost flat, 12.5% of the cold/warm-pair estimates sit at the $\pm$ 75 edge, and the sign is opposite to the good zone. Not used.
- **Far field (1025 m onwards):** the correlation at the best shift (0.173) equals the control (0.175), so the best lag is essentially random. Not interpreted.

**Units.** No frequency calibration is stored, so shifts are in bins, not Hz. The cold/warm pair gives $$36 \: \text{bins} \: / \: 6.86 \text{°C} = 5.25 \: \text{bins/°C}$$
Task 2 refines this to 5.33 bins/°C.

#### 2.2.2 Axis 1 - Time

The output of `axis_time` shows that the timestamps are strictly increasing and contain no duplicates (3041 unique values out of 3041). There are no NaNs in `Trace/Timestamps` or `Electrical/Timestamps`, and the two time bases are identical. The length of cube axis 1 equals the number of timestamps, and there are no gaps (no interval greater than 1.5 times the median of 57 s).

| Interval min | Interval median | Interval mean | Interval max | Interval std | Start (Europe/Lisbon)        | End (Europe/Lisbon)          | Duration |
| ------------ | --------------- | ------------- | ------------ | ------------ | ---------------------------- | ---------------------------- | -------- |
| 54 s         | 57 s            | 56.83 s       | 60 s         | 0.48 s       | 2026-09-18 00:00:27 | 2026-09-19 23:59:45 | 47.99 h  |

<p align="center">
    <img src="figures/axis_time.png" alt="Histogram of sampling intervals; median 57 s, no gaps" />
</p>
<p align="center">
    <em>Figure 2 - Time axis. Distribution of intervals between consecutive timestamps.</em>
</p>

**Conclusion:** axis 1 is time, with roughly one acquisition per minute over 48 hours and no gaps. The sampling is nearly regular but not perfectly uniform (54-60 s).

---

#### 2.2.3 Axis 2 - Position

A position is invalid if it is constant or saturated (more than 99% of its bins at the maximum) at the cold instant.

| Category          | Count        | Index range | Position (m) |
| ----------------- | ------------ | ----------- | ------------ |
| Constant (dead)   | 100          | 42-141      | 422-521      |
| Saturated         | 102          | 40-141      | 420-521      |
| **Invalid total** | 102          | 40-141      | **420-521**  |
| Valid             | 1782 of 1884 | -           | -            |

At the warm instant the saturated block shrinks to 420-501 m. The cold mask is used because the cold spectrum is the reference. The largest valid segment is 522-2263 m. The cause of the saturation is unknown.

**Neighbouring positions.** The correlation between positions is 0.40 at 1 point, 0.19 at 2 points and about zero from 5 points on. Neighbours share some information, so the 503 positions of the good zone are not 503 independent measurements (roughly 100-170 are).

<p align="center">
    <img src="figures/axis_position.png" alt="Position quality: mean level, spectral contrast and saturation flag along the fiber" />
</p>
<p align="center"><em>Figure 3 — Position axis at the cold instant.</em></p>

### 2.3 Analysis zones

| Metric                    | 380-419 m<br>near field | 420-521 m<br>invalid | 522-1024 m<br>**good zone** | 1025-2263 m<br>far field |
| ------------------------- | ----------------------: | -------------------: | --------------------------: | -----------------------: |
| Valid positions           |                      40 |                    - |                     **503** |                     1239 |
| Median shift (bins)       |                   −66.5 |                    - |                   **+36.0** |                    −35.0 |
| Within ±5 bins of median  |                   32.5% |                    - |                   **64.4%** |                    10.4% |
| Correlation at best shift |                   0.318 |                    - |                   **0.298** |                    0.173 |
| Correlation at zero shift |                  −0.099 |                    - |                  **−0.010** |                   +0.002 |
| Control (wrong position)  |                   0.163 |                    - |                   **0.150** |                    0.175 |
| Pinned at ±75 bins        |                   12.5% |                    - |                    **0.0%** |                     4.6% |

"Within $\pm$ 5 bins" measures how well estimates agree with each other, not accuracy. "Pinned" means the true peak may lie outside the search window. The pinned fractions here are for the cold/warm pair; the all-instant fractions are in [section 3.4](#34-differences-along-the-fiber). Only the good zone passes all three tests: its correlation is about twice the control, it is near zero at zero shift, and its estimates agree far more than chance.

### 2.4 What I use and how much I trust it

| Item           | What I use                      | Confidence                           |
| -------------- | ------------------------------- | ------------------------------------ |
| Time axis      | 3041 samples, ~57 s, 48 h       | High                                 |
| Position axis  | 380-2263 m, 1 m step            | Medium (step inferred)               |
| Invalid block  | 420-521 m excluded              | High                                 |
| Near field     | 380-419 m not used              | High (not usable)                    |
| Good zone      | 522-1024 m, +36 bins            | High                                 |
| Far field      | 1025-2263 m, not interpreted    | Low                                  |
| Temperature    | Electrical sensor, °C           | Medium (units inferred)              |
| Shift unit     | Bins                            | No frequency calibration stored      |

---

## 3. Task 2 - What is the fiber doing?

Task 2 estimates the shift of every good-zone position at every instant and converts it to an inferred temperature.

### 3.1 Method

For each of the 503 positions (522-1024 m) and each of the 3041 instants, the spectrum is correlated with the cold spectrum of the same position, using an FFT and a $\pm$ 75-bin window. The lag of the maximum is `shift(t, z)`, and the correlation at that lag is `r(t, z)`.

An estimate is used only if `r >= 0.3` and the shift is not pinned at $\pm$ 75. The threshold is a heuristic, not a significance test. The good-zone run writes `results/shift.npz`; the full-fiber screening writes `results/shift_full.npz`.

**Sanity check.** The cold instant gives 0 bins (r = 1.000). The warm instant gives +36.0 bins (median r = 0.298), matching Task 1. 86.0% of the good-zone estimates are usable, and a median of 465 of 503 positions per instant.

### 3.2 Inferred temperature

<p align="center">
    <img src="figures/temperature_map.png" alt="Inferred temperature along the good zone over 48 h" width="950" />
</p>
<p align="center"><em>Figure 4 - Electrical sensor (reference) and temperature inferred.</em></p>

The good zone moves as one block. On the two warm afternoons the median shift reaches +36 bins (about +6.8 °C) and the two daily cycles repeat with the same shape. The block median is coherent; individual positions are noisy, especially at the edges.

**Limit of the model.** The correlation at the best shift is 1.0 at the reference and 0.30 at the warm maximum. Shifting the cold spectrum reproduces the *position* of the spectral features well, but only part of their *shape*. The `r >= 0.3` mask does not drive the result: at the warm maximum only 49% of positions pass, yet the median shift is still +36 bins.

### 3.3 Comparison with the sensor

| Measure                  | Value                                       |
| ------------------------ | ------------------------------------------- |
| Correlation (n = 3041)   | **r = 0.966**                               |
| Sensitivity              | **5.33 bins/°C** (cold/warm pair: 5.25)     |
| Apparent lag             | **+48 min** (the shift lags the sensor)     |
| Median r at warm peak    | 0.30                                        |

The two days overlap, so the response is repeatable. The lag may mean the fiber responds more slowly, or that the sensor sits closer to the heat source; the data cannot tell which.

### 3.4 Differences along the fiber

Each 50 m block has a median r with temperature of 0.94-0.97, a sensitivity of 4.3-6.0 bins/°C and a lag of 44-61 min. The central block 672-921 m is the most stable (5.3-5.7 bins/°C). The last three positions (1022-1024 m) are an edge effect and should be ignored.

These differences are descriptive: the 50 m blocks were chosen for display and the per-position values oscillate on a 10-20 m scale. The data support **one continuous zone** with a slightly uneven response, not separate segments.

**Full-fiber check.** The same estimator was run on all 1782 valid positions. `Usable` is the fraction of position-time estimates passing the mask; `warm` is the fraction of positions usable at the warm peak, and `warm shift` is the median shift among those positions. `r(T) per position` is the median of each position's Pearson r against the sensor on its usable instants, using only positions with at least 50 usable instants (38 of the 40 near-field positions; all others qualify); `r(T) band median` correlates the band's median shift with the sensor. The two differ when the mask censors the warm half.

| Band (m) | Positions | Usable | Usable at warm peak | Median shift at warm peak (bins) | Median r_peak | Median r(T), per position | r(T), band median |
|---|---:|---:|---:|---:|---:|---:|---:|
| 380-419 | 40 | 59.9% | 72.5% | −64.0 | 0.747 | −0.788 | −0.800 |
| 522-1024 | 503 | 86.0% | 48.7% | **+36.0** | 0.457 | 0.957 | 0.966 |
| 1025-1099 | 75 | 51.5% | 8.0% | +41.0 | 0.485 | 0.829 | 0.517 |
| 1100-1199 | 100 | 33.6% | 2.0% | −40.0 | 0.447 | 0.885 | 0.132 |
| 1200-2263 | 1064 | 34.2% | 0.9% | −39.5 | 0.443 | 0.851 | −0.517 |

The at-limit fractions are 21.6%, 0.02%, 2.35%, 2.50% and 3.07%. Only the good zone has a band-median shift that tracks the sensor (r = 0.966). The 1025-1099 m band is transitional: half its estimates are usable, but only 8.0% at the warm peak, and its band-median correlation is 0.52. Beyond 1100 m the band median does not track the sensor (r = 0.13 and −0.52), and the warm-peak median shift is −40.0 and −39.5 bins, opposite to the good zone. The high per-position r(T) in the far field is a selection effect: it is computed only on the estimates that survive the mask, and almost none survive at the warm peak. The boundary at 1024/1025 m is therefore a conservative cut through a gradual transition, not a hidden coherent zone.

### 3.5 Why the zones differ

These are hypotheses, not measurements.

| Zone        | What the data show                                                                                   | Likely reason                                                        | How I would test it                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| 380-419 m   | Flat spectrum; shift at the search edge; r(T) = −0.79; 21.6% at ±75                                    | Launch or connector region, or a different fiber section              | OTDR; inspect launch and connector; repeat with a different launch     |
| 420-521 m   | Saturated at cold; shrinks to 420-501 m at warm                                                       | Strong reflection or covered section driving the ADC to its limit     | Raw ADC histogram; known attenuator; connector inspection              |
| 522-1024 m  | High contrast; +36 bins; r = 0.966; 86.0% usable                                                       | Well-coupled, uniform sensing section                                 | Independent temperature reference; controlled heating/cooling          |
| 1025-2263 m | 1025-1099: 51.5% usable, r(T) band = 0.52; >1100: r(T) band = 0.13/−0.52, warm median +41 / −40/−39.5 bins | Gradual loss of SNR, splices/bends, or a non-translating response     | OTDR; amplitude vs position; change-point test on the full-fiber field |

The near field and the invalid block may be one physical feature seen two ways. The zones differ mainly in **signal quality**, not necessarily in temperature. Only the good zone supports a temperature reading. The 1025-1099 m band is a transition and is not used quantitatively; beyond 1100 m the band median does not track the sensor, so the far field is not "cold" — it is unmeasured.

---

## Limits and how I would test them

The electrical sensor is a single point. It validates the time trend, the order of magnitude of the response and the repeatability of the two days. It cannot validate the spatial temperature distribution, the absolute calibration, or the split between temperature and strain.

| Limit                                                                                     | How I would test it                                                       |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| The 1 m step is inferred from the dataset name                                            | OTDR trace; compare with the known fiber length                           |
| The cause of the 420-521 m saturation is unknown                                          | Raw ADC histogram; known attenuator; inspect the connector                |
| No frequency calibration: shifts are in bins, not Hz                                      | Interrogator calibration; controlled temperature step                     |
| The `r ≥ 0.3` threshold is heuristic; only 49% of good-zone positions pass at the warm peak | Shuffled null distribution; sweep the threshold; bootstrap the median     |
| The +48 min lag is apparent, not a thermal time constant                                  | Controlled heating step with sensor and fiber side by side                |
| The 5.33 bins/°C comes from one 48 h record and one point sensor                          | Independent reference (several probes); repeat on another day             |
| Temperature and strain both shift the spectrum                                            | Strain-free reference fiber; independent strain measurement               |
| The pure-shift model misses the shape change (r falls to 0.30 at the warm peak)           | Fit a model with broadening and amplitude changes                         |
| The 50 m blocks and the 1024/1025 m boundary are choices                                  | Change-point test on the existing full-fiber field                        |
| The cold/warm pair is 11.4 h apart, not a controlled step                                 | Controlled step; several sensors                                          |

## What I would do next

These checks would test how far the good-zone result generalises. None of them is needed to support the +36-bin result; they target the assumptions that are still choices.

| Priority | Check | Data / effort | Decision it would change |
|---|---|---|---|
| 1 | Change-point on the full-fiber field, with a threshold sweep, shuffled null and block bootstrap | existing `shift_full.npz`; hours | Whether 1024/1025 m is a real boundary, and whether the `r ≥ 0.3` mask drives the conclusion |
| 2 | Controlled temperature step | lab; days | Separates temperature, strain and lag; gives a real bins/°C calibration |
| 3 | OTDR and connector inspection | field; days | Confirms the 1 m step, the 420-521 m saturation and the 1024/1025 m transition |
| 4 | Independent temperature probes along the fiber | field; days-weeks | Tests whether one point sensor represents the spatial map |
| 5 | Repeat the 48 h acquisition | field; weeks | Tests repeatability, drift and installation effects |

I would start with the change-point and mask checks because they use data I already have and can change the zone definition. The controlled step and the OTDR come next because they resolve the physical ambiguity. Independent probes are the only way to validate the spatial map. A repeat acquisition is the most expensive and would come last.

I would not convert bins to Hz without a frequency calibration, extend the temperature map into the far field, or claim a temperature/strain separation without an independent strain measurement. The 503 positions are also not 503 independent samples.

## How I used AI tools

I used AI to structure the analysis, draft the plotting code and review this README. I also used it to challenge my interpretation (search-window sensitivity, the near-field artifact, the far-field control), not to generate results. Every number here was produced by the scripts in this repository and re-run against the HDF5. I checked the cold/warm instants, the invalid block, the per-zone table, the spatial correlation and the time-axis labels independently.
