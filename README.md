# FiberSight challenge

Analysis of a distributed fiber-sensing data cube (frequency × time × position) recorded over 48 hours together with an electrical (temperature-like) sensor.

## Key results

| Item                 | Result                                                            |
| -------------------- | ----------------------------------------------------------------- |
| Data cube            | `(502, 3041, 1884)` = frequency × time × position                 |
| Time axis            | 3041 samples, ~57 s apart, 47.99 h, no gaps                       |
| Position axis        | 380–2263 m, 1 m step (inferred)                                   |
| Invalid block        | 420–521 m (102 positions), excluded                               |
| Good zone            | 522–1024 m                                                        |
| Cold → warm shift    | **+36 bins** (median, good zone); 64% of positions within ±5 bins |
| Apparent sensitivity | ~5.2 bins/°C from the cold/warm pair; **5.33 bins/°C** from the full-time series |
| Shift vs sensor      | **r = 0.966** (n = 3041); apparent lag **+48 min**                |
| Usable estimates     | 86.0% of position-time pairs; median 465 of 503 positions per instant |
| Shift unit           | Bins (no frequency calibration stored in the file)                |

## 1. How to run

### 1.1 Requirements

Python 3.13 with `h5py`, `numpy`, `scipy`, `pandas` and `matplotlib`.

### 1.2 Data

Place `challenge_main.hdf5` in `data/`. The file is excluded from the repository by `.gitignore`.

### 1.3 Commands

From the repository root:

```
py -3 scripts/01_understand_data.py
py -3 scripts/02_what_fiber_doing.py          # quick low-resolution check
py -3 scripts/02_what_fiber_doing.py --full   # full run, ~1.5 min
```

| Script                   | Task   | Output                                                                                                                                                                                                 |
| ------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `01_understand_data.py`  | Task 1 | Prints the file inventory and per-axis checks; writes `axis_time.png`, `axis_position.png`, `axis_frequency_heatmap.png` to `figures/`                                                                 |
| `02_what_fiber_doing.py` | Task 2 | Quick check by default; `--full` writes `results/shift.npz` and `task2_shift_heatmap.png`, `task2_shift_vs_temperature.png`, `task2_spatial_response.png` to `figures/`                                 |

In Task 1, the figures are saved as the script runs, but they are only displayed together at the end of the run; close the windows to finish the script. Task 2 saves its figures without opening any window, so it can run unattended.

### 1.4 Repository layout

```
data/       raw HDF5 file (not versioned)
scripts/    01_understand_data.py, 02_what_fiber_doing.py
figures/    generated figures
results/    generated arrays (not versioned)
```

---

## 2. Task 1 – Understanding the data

This section describes the structure of the raw HDF5 file and verifies, axis by axis, what each dimension of the data cube represents.

### 2.1 File structure

The inventory was produced with `h5py` without loading the full cube into memory.

```python
with h5py.File(path, "r") as f:
    print("Root attributes:", dict(f.attrs))  # Root attributes: {}
```

The root group has **no attributes**, so the file provides no file-level metadata (units, sampling rate, start time, calibration, acquisition configuration). The only metadata is a `status` attribute on three of the four datasets.

| Dataset                 | Shape               | Dtype     | Chunks          | Compression | Status      | Content                                                                          |
| ----------------------- | ------------------- | --------- | --------------- | ----------- | ----------- | -------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `(1, 3041)`         | `float32` | `(1, 1024)`     | None        | None        | One value per instant; most likely temperature in °C <ins>(units inferred)</ins> |
| `Electrical/Timestamps` | `(1, 3041)`         | `float64` | `(1, 1024)`     | None        | `streaming` | One timestamp per instant                                                        |
| `Trace/POINTS_380:2264` | `(502, 3041, 1884)` | `float32` | `(16, 32, 157)` | None        | `completed` | 3-axis data cube (see [section 2.2](#22-axes-of-the-data-cube))                  |
| `Trace/Timestamps`      | `(1, 3041)`         | `float64` | `(1, 1024)`     | None        | `completed` | One timestamp per instant; same time base as `Electrical/Timestamps`             |

`Electrical/Timestamps` has status `streaming`, so the acquisition may still have been running when the file was written. The series is nevertheless complete: 3041 values, no NaNs, range from 18.57 to 25.43, consistent with °C. Its time base is identical to `Trace/Timestamps` ([section 2.2.2](#222-axis-1--time)).

#### Preview of the first values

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

`Trace/POINTS_380:2264` has shape `(502, 3041, 1884)`. The three axes are interpreted as follows:

| Axis | Size | Hypothesis                                              | Evidence                                                                                    | Status                                                                  |
| ---- | ---- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 0    | 502  | **Frequency** (spectral bins)                           | By elimination; the challenge PDF says the spectrum of each point shifts along frequency    | <ins>Inferred</ins>; checked in [section 2.2.1](#221-axis-0--frequency) |
| 1    | 3041 | **Time**                                                | 3041 is the length of both `Timestamps` vectors                                             | <ins>Verified</ins> ([section 2.2.2](#222-axis-1--time))                |
| 2    | 1884 | **Position** along the fiber, 380 m to 2264 m, 1 m step | Dataset name `POINTS_380:2264` gives the half-open range [380, 2264), and 2264 − 380 = 1884 | Range <ins>verified</ins> by name; 1 m step <ins>inferred</ins>         |

---

#### 2.2.1 Axis 0 – Frequency

Each position has a 502-sample spectrum. When the fiber environment changes, the spectrum shifts along this axis. To measure the shift, the **cold spectrum of each position** was used as the reference (2026-09-19 07:15, 18.57 °C), and the warm spectrum of the **same position** (2026-09-19 18:39, 25.43 °C) was correlated against it, searching lags of $\pm$ 75 bins. Null lag means no shift; a positive lag means the warm spectral features sit at higher bin indices. Figure 1 displays $\pm$ 200 bins for context; the estimate itself is restricted to $\pm$ 75.

<p align="center">
    <img src="figures/axis_frequency_heatmap.png" alt="Cold-to-warm correlation surface; ridge at +36 bins in 522–1024 m" width="900" />
</p>
<p align="center"><em>Figure 1 — Frequency axis. Cold→warm cross-correlation surface. Grey: positions invalid at the cold instant (420–521 m); white line: ridge where r ≥ 0.25; dashed lines: zone boundaries. The ridge sits at +36 bins in 522–1024 m.</em></p>

**Result.** In 522–1024 m the correlation shows a clear and spatially coherent peak at a median shift of **+36 bins**. Of the 503 positions in this zone, 64% have their best lag within ±5 bins of that median and 89% within ±10 bins. If the best lag were drawn uniformly from the ±75-bin search window, the chance of falling that close to the median would be only 7.3% and 13.9%, so the agreement is far above chance. The peak is also specific to the shift. The correlation at zero shift is essentially zero (median −0.010), and the control, which correlates the cold spectrum of one position with the warm spectrum of a different one, gives 0.150, while the real peak reaches 0.298. The similarity between the cold and warm spectra therefore does not come from the general spectral shape or from a generic cold/warm resemblance, but from the displacement of each position's own spectral pattern.

The other two zones behave differently. In the near field (380–419 m) the spectrum is nearly flat (contrast ~1.5), the median shift is −66.5 bins and 12.5% of the positions are pinned at the ±75-bin edge, which means the true peak may lie outside the search window. The correlation at the best shift there (0.318) is about twice its control (0.163), so it is not pure noise, but a low-contrast spectrum offers little to correlate on, the shift has the opposite sign to the good zone, and it sits close to the edge of the window. For these reasons the near field is not used, and its shift is treated as unconfirmed rather than as a measurement. In the far field (1025 m onwards) the peak broadens and the median correlation at the best shift (0.173) is indistinguishable from the control (0.175). The fractions within ±5 and ±10 bins of the zone median are only 10.4% and 20.0%, about 1.4 times the chance baseline, so the best lag in this zone is effectively random, and the shift is not interpreted as temperature.

**Units.** The file stores no frequency calibration, so every shift is expressed in bins and cannot be converted to hertz. Dividing the +36-bin shift by ΔT = 6.86 °C gives an apparent sensitivity of about 5.2 bins/°C from this single cold/warm pair, and Task 2 refines it to 5.33 bins/°C using the whole time series. The word "apparent" is deliberate: the shift is compared with an electrical sensor at a single point, and strain or a drift of the interrogator, not only temperature, could contribute to it.

---

#### 2.2.2 Axis 1 – Time

The output of `axis_time` shows that the timestamps are strictly increasing and contain no duplicates (3041 unique values out of 3041). There are no NaNs in `Trace/Timestamps` or `Electrical/Timestamps`, and the two time bases are identical. The length of cube axis 1 equals the number of timestamps, and there are no gaps (no interval greater than 1.5 times the median of 57 s).

| Interval min | Interval median | Interval mean | Interval max | Interval std | Start (Europe/Lisbon)        | End (Europe/Lisbon)          | Duration |
| ------------ | --------------- | ------------- | ------------ | ------------ | ---------------------------- | ---------------------------- | -------- |
| 54 s         | 57 s            | 56.83 s       | 60 s         | 0.48 s       | 2026-09-18 00:00:27 | 2026-09-19 23:59:45 | 47.99 h  |

<p align="center">
    <img src="figures/axis_time.png" alt="Histogram of sampling intervals; median 57 s, no gaps" />
</p>
<p align="center">
    <em>Figure 2 — Time axis. Distribution of intervals between consecutive timestamps.</em>
</p>

**Conclusion:** axis 1 is time, with roughly one acquisition per minute over 48 hours and no gaps. The sampling is nearly regular but not perfectly uniform (54–60 s).

---

#### 2.2.3 Axis 2 – Position

Positions are flagged as invalid when they are constant (zero standard deviation across frequency) or saturated (more than 99% of the bins equal to the maximum value). The constant positions are a subset of the saturated ones, so the invalid total equals the saturated count.

| Category          | Count        | Index range | Position (m) |
| ----------------- | ------------ | ----------- | ------------ |
| Constant (dead)   | 100          | 42–141      | 422–521      |
| Saturated         | 102          | 40–141      | 420–521      |
| **Invalid total** | 102          | 40–141      | **420–521**  |
| Valid             | 1782 of 1884 | –           | –            |

At the warm extreme the saturated block retreats to **420–501 m**: positions 502–521 m are valid at the warm instant but saturated at the cold instant. The mask used for the cold-warm comparison is the **cold-instant mask** (420–521 m), because the cold spectrum is the reference. Positions 502–521 m are therefore excluded, but they lie just outside the good zone, which starts at 522 m.

**Largest continuous valid segment:** indices 142–1883, i.e. **522–2263 m**. The short valid stretch at 380–419 m (indices 0–39) is not used.

**Spatial correlation.** To test whether neighboring positions carry independent information, I computed the median correlation between positions separated by 1, 2, 5, 10, 20, 50, 100 and 500 points on the largest valid segment, after removing the mean profile per frequency. The correlation is 0.40 at 1 point and 0.19 at 2 points, but it falls to −0.015 at 5 points and stays at zero (|r| ≤ 0.007) at larger distances, in line with the shuffled-position reference of 0.002. Adjacent positions therefore share part of their information, probably because the spatial resolution of the instrument is coarser than the 1 m sampling step, whereas positions a few points apart are effectively independent. This has two consequences. First, the spectrum of each position behaves like a random and unique pattern, which is what allows it to be tracked as a fingerprint between the cold and warm instants. Second, the 503 positions of the good zone are not 503 independent measurements: assuming a correlation length of 3 to 5 points, the effective sample size is closer to 100–170, which should be kept in mind when the agreement percentages are read as evidence.

<p align="center">
    <img src="figures/axis_position.png" alt="Position quality: mean level, spectral contrast and saturation flag along the fiber" />
</p>
<p align="center"><em>Figure 3 — Position axis and trust map at the cold instant.</em></p>

The cause of the saturated block is not known; a covered fiber, a connector or ADC saturation are possible.

---

### 2.3 Analysis zones

The index ranges are 0–39 (380–419 m), 40–141 (420–521 m), 142–644 (522–1024 m) and 645–1883 (1025–2263 m). Metrics are rows so that each name can be read in full; this is also how the `axis_frequency` output is printed.

| Metric | 380–419 m<br>near field, unused | 420–521 m<br>invalid / saturated | 522–1024 m<br>**good zone** | 1025–2263 m<br>far field, low confidence |
| --- | ---: | ---: | ---: | ---: |
| Valid positions | 40 | – | **503** | 1239 |
| Median shift (bins) | −66.5 | – | **+36.0** | −35.0 |
| Positions within ±5 bins | 32.5% | – | **64.4%** | 10.4% |
| Positions within ±10 bins | 77.5% | – | **88.7%** | 20.0% |
| Correlation at best shift | 0.318 | – | **0.298** | 0.173 |
| Correlation at zero shift | −0.099 | – | **−0.010** | +0.002 |
| Control (wrong position) | 0.163 | – | **0.150** | 0.175 |
| Pinned at ±75 bins | 12.5% | – | **0.0%** | 4.6% |

"Within ±5 bins" is the fraction of positions whose best lag lies within five bins of the zone median; it measures how consistent the estimates are with each other, not whether they are statistically significant. "Pinned at ±75 bins" is the fraction whose best lag sits on the search edge; those estimates are censored rather than measured, because the true peak may lie outside the window. "Control (wrong position)" is the cold spectrum of each position against the warm spectrum of another valid position 50 positions away. The 420–521 m block has no statistics because it contains no valid positions at the cold instant.

Under a uniform random lag in ±75 bins, the chance of landing within ±5 / ±10 bins of the median is 11/151 = **7.3%** / 21/151 = **13.9%**. The good zone's 64.4% / 88.7% is about **9× / 6×** that baseline; the far field's 10.4% / 20.0% is only about **1.4×**, i.e. essentially chance. These are descriptive references, not formal significance tests.

Taken together, only the good zone satisfies three conditions at once: its correlation at the best shift is about twice the control, its correlation at zero shift is near zero, and its estimates agree with each other far more than chance would allow. The near field has a high correlation at the best shift but fails the reliability conditions (flat spectrum, shifts at the window limit), and the far field fails the first one, since its correlation is no better than the control.

---

### 2.4 What I use and how much I trust it

| Item           | What I use                      | Evidence                              | Confidence              |
| -------------- | ------------------------------- | ------------------------------------- | ----------------------- |
| Time axis      | 3,041 samples, ~57 s, 48 h      | Figure 2; timestamp checks            | High                    |
| Position axis  | 380–2263 m, 1 m step (<ins>inferred</ins>) | Dataset name; spatial r = 0.40 at 1 m | Medium (step <ins>inferred</ins>)  |
| Invalid zone   | 420–521 m excluded              | Figure 3; 102 positions               | High                    |
| Near field     | 380–419 m not used              | Contrast ~1.5; shift near ±75         | High (not usable)       |
| Good zone      | 522–1024 m                      | Contrast ~10; +36 bins; 64% within ±5 | High                    |
| Far field      | 1025–2263 m, lower confidence   | Contrast falls; r ≈ control           | Low                     |
| Frequency axis | Confirmed                       | Coherent +36-bin shift                | High in good zone       |
| Shift unit     | Bins                            | No frequency calibration stored       | —                       |
| Temperature    | Electrical sensor, °C <ins>inferred</ins>  | No NaNs; 18.57–25.43                  | Medium (units <ins>inferred</ins>) |

The table summarizes how each part of the data is used and why. The time axis is rated high because every integrity check passes and the sampling is regular. The position axis is rated medium only because the 1 m step is inferred from the dataset name; the range itself is verified, and the 0.40 correlation between adjacent points is at least compatible with a dense sampling grid. The invalid block is excluded with high confidence because its 102 positions are saturated at the cold instant, and the near field is excluded because its low contrast and its shifts at the window limit make it unmeasurable with this method. Only the good zone is interpreted: its spectra have high contrast, its shift is coherent across positions, and it separates clearly from the control. The far field is kept as a reference of what the method returns when there is no usable signal. The frequency-axis hypothesis was first inferred by elimination, but it is now supported by the coherent +36-bin shift in the good zone and by the correlation of that shift with the electrical sensor over the full-time series (r = 0.966), so I treat it as confirmed in that zone and nowhere else. The interpretation of the electrical sensor as a temperature in °C remains an inference about units.

**Task 2 method.** Use the good zone (522–1024 m), the cold instant as reference and the same ±75-bin search. Mask estimates with r < 0.3 or at the search limit. The near field and the invalid block are excluded; the far field is reported but not interpreted.


## 3. Task 2 – What is the fiber doing?

Task 2 estimates the spectral shift of every position in the good zone at every instant, then reduces the resulting `shift(t, z)` field to three views: the space-time heatmap, the good-zone median against the electrical sensor, and the per-position response along the fiber.

### 3.1 Method

For every position in 522–1024 m (503 positions) and every instant (3041 samples, ~57 s), the current spectrum was cross-correlated with the **cold spectrum of the same position** (2026-09-19 07:15:31, 18.57 °C). The search window was $\pm$ 75 bins, the same as in Task 1. The normalized cross-correlation (Pearson r at each lag) was computed by FFT; the lag of its maximum is `shift(t, z)` and the correlation at that lag is `r(t, z)`. Lag 0 means no shift; positive means the current spectral features sit at higher bin indices than the cold reference.

An estimate is used only when `r ≥ 0.3` and the shift is not pinned at the $\pm$ 75 boundary. The threshold is heuristic, not a significance test. The full run takes about 1.5 min and writes `results/shift.npz` with `shift`, `r_peak`, `r_zero`, the masks, the median series and the axes.

**Sanity checks.** A low-resolution pass (52 positions × 307 times) was run first: cold 0 bins / r = 1.000, warm +37 bins / r = 0.286. The full run reproduces the cold check and gives **cold 0 bins / r = 1.000** and **warm +36.0 bins / median r = 0.298**, matching Task 1. The median number of usable positions is 465 of 503 per instant (minimum 219, near the warm maximum); 86.0% of all position-time estimates pass the mask; only 0.02% sit at the $\pm$ 75 limit. All 503 positions have at least 200 usable instants except 522 m (85), which is treated as an edge.

### 3.2 Shift over time and along the fiber

<p align="center">
    <img src="figures/task2_shift_heatmap.png" alt="Temperature, spectral shift and correlation over 48 h in the good zone" width="950" />
</p>
<p align="center"><em>Figure 4 — Task 2. Top: electrical sensor (°C inferred). Middle: shift relative to the cold spectrum of the same position; 0 = cold reference, +36 = warm expected. Bottom: Pearson r at the best lag. Grey dotted lines mark the cold and warm instants. The pale bands in the middle panel are intermediate shifts during the transitions, not missing data.</em></p>

The good zone moves as one block. At the cold reference the shift is 0 across the whole segment; during the two warm afternoons the median rises to +36 bins and the whole segment moves together. The two diurnal cycles repeat with the same shape, and no position stays behind or jumps independently. The transitions take a few hours and the field is smooth in both time and position.

The quality panel shows the limit of the pure-shift model. `r` is 1 at the reference (by construction), 0.67 at the first cold minimum (18.6 °C), and 0.30 at the warm maximum. Among usable estimates the overall median is 0.46. The per-instant median `r` decreases with temperature (r = −0.93 against the sensor): shifting the cold spectrum reproduces the **position** of the spectral features very well, but only part of their **shape**, and the mismatch grows as the temperature moves away from the reference.

The mask is not driving the +36 result. At the warm maximum it keeps 245 of 503 positions (49%), yet the median shift there is still +36 bins; over all positions it is also +36 bins. A low `r` at the warm extreme means the spectrum has changed shape relative to the cold reference, not that the shift is wrong. Shifts are censored only when they reach $\pm$ 75 bins.

### 3.3 Comparison with the temperature sensor

<p align="center">
    <img src="figures/task2_shift_vs_temperature.png" alt="Good-zone median shift versus electrical sensor" width="950" />
</p>
<p align="center"><em>Figure 5 — Task 2. Left: good-zone median shift and electrical sensor over time. Right: median shift vs sensor, coloured by hours since start, with the linear fit. Fit: 5.33 bins/°C; r = 0.966; apparent lag +48 min.</em></p>

The median shift follows the sensor over both cycles: **r = 0.966** (n = 3041), slope **5.33 bins/°C**, apparent lag **+48 min** (cross-correlation within $\pm$ 2 h; positive means the shift lags the sensor). The two days overlap in the scatter, so the response is repeatable; the residual spread around the fit is ~3 bins (std), and the scatter shows a narrow hysteresis loop rather than a single-valued curve.

The sensitivity is consistent with the cold/warm pair: 36 bins / 6.86 °C = 5.25 bins/°C, versus 5.33 bins/°C from the full record. The lag is **apparent**: the fiber/cable may respond more slowly than the electrical sensor, the sensor may be closer to the heat source, or both. The data cannot separate these effects.

### 3.4 Segments that behave differently

<p align="center">
    <img src="figures/task2_spatial_response.png" alt="Per-position sensitivity, correlation and lag along the good zone" width="950" />
</p>
<p align="center"><em>Figure 6 — Task 2. Per-position sensitivity, correlation with temperature and lag along the good zone. Thin lines: individual positions; thick lines: 31 m rolling median.</em></p>

Each position was fitted with `shift(t, z) = a(z)·T(t) + b(z)` on its usable instants, and its lag against the sensor was estimated by cross-correlation. The response is spatially coherent: the block-median correlation with temperature is 0.94–0.97 in all full 50 m blocks, and the block-median lag stays within 44–61 min. The sensitivity varies smoothly around 5.2 bins/°C:

| Block (m)  | Median sensitivity (bins/°C) | Median r with T | Median lag (min) | Positions |
| ---------- | ---------------------------: | --------------: | ---------------: | --------: |
| 522–571    |                        +5.23 |           0.956 |              +53 |        50 |
| 572–621    |                        +4.36 |           0.943 |              +61 |        50 |
| 622–671    |                        +5.14 |           0.944 |              +53 |        50 |
| 672–721    |                        +5.55 |           0.962 |              +49 |        50 |
| 722–771    |                        +5.55 |           0.960 |              +48 |        50 |
| 772–821    |                        +5.32 |           0.959 |              +48 |        50 |
| 822–871    |                        +5.57 |           0.963 |              +45 |        50 |
| 872–921    |                        +5.66 |           0.970 |              +44 |        50 |
| 922–971    |                        +6.03 |           0.958 |              +46 |        50 |
| 972–1021   |                        +4.30 |           0.949 |              +45 |        50 |
| 1022–1024  |                        +3.12 |           0.777 |              +49 |         3 |

The central block 672–921 m is the most stable (5.3–5.7 bins/°C, r ≥ 0.96). The 972–1021 m block has the lowest sensitivity (4.30); the 572–621 m block is slightly higher (4.36) but has the longest lag (+61 min). The last three positions (1022–1024 m) are an edge effect (3.12 bins/°C, r = 0.78) and should not be interpreted. The 522–571 m median uses 49 positions, because 522 m has only 85 usable instants.

These block differences are descriptive. The per-position curves oscillate on a scale of ~10–20 m, and the 50 m blocks were chosen for display, not by a change-point test. The data support **one continuous sensing zone** with a slightly non-uniform response, not separate segments with different behaviour.

### 3.5 What the sensor can and cannot tell

The electrical sensor is a single point. It validates:

- the temporal trend over 48 h and two cycles (r = 0.966);
- the order of magnitude of the response (5.33 bins/°C, consistent with 5.25 bins/°C from the cold/warm pair);
- the repeatability of the two days.

It cannot validate:

- the spatial distribution of temperature — the shift field is coherent, but that does not prove the temperature is uniform;
- the absolute frequency calibration — shifts are in bins, not Hz;
- the separation of temperature and strain — a pure spectral shift can be produced by either;
- the cause of the residual shape change (r falls from 0.67 near the cold minimum to 0.30 at the warm maximum): temperature-dependent broadening, strain or drift are all possible.

The +48 min lag is an apparent cross-correlation lag, not a calibrated thermal time constant. The 0.3 threshold is heuristic, and the good/far boundary at 1024/1025 m remains a choice.

## What I don't trust

- **The 1 m position step** is <ins>inferred</ins> from the dataset name, not independently <ins>verified</ins>.
- **The cause of the 420–521 m saturation** is unknown. I exclude the block, but I cannot say whether it is a connector, covered fiber or ADC saturation.
- **The frequency calibration is not stored.** All shifts are in bins; I cannot convert them to Hz or to an absolute temperature.
- **The near-field and far-field shifts are not physical.** The near field has low spectral contrast and its best lag reaches the −75 search limit; the far field has r ≈ control (0.173 vs 0.175) and no coherent ridge.
- **The 0.3 correlation threshold is heuristic**, not a significance test.
- **The +48 min lag is apparent**, not a calibrated thermal time constant. The sensor and the fiber may have different thermal inertia, and the sensor's location is unknown.
- **The 5.33 bins/°C sensitivity is an apparent calibration** from one 48 h record. It assumes the single-point sensor is representative of the fiber and that strain and drift are negligible; it is not an absolute temperature calibration.
- **The pure-shift model captures the peak position, not the full spectral shape.** The correlation at the best lag falls from 1.0 at the reference to 0.30 at the warm maximum; the residual shape change is not interpreted.
- **The per-block sensitivity differences are descriptive.** The 50 m blocks were not chosen by a change-point test, the per-position curves oscillate, and the first/last positions are edge effects.
- **At the warm maximum only 49% of positions pass the r ≥ 0.3 mask.** The median shift is still +36 bins, but the warm estimate rests on a subset of the zone.
- **The cold/warm pair is 11.4 h apart**, not a controlled step. Strain, drift or a change in the interrogation system may contribute to the +36 bins.
- **The electrical sensor is a single point.** It can validate the temporal trend in Task 2, not the spatial distribution of temperature.
- **The good/far boundary at 1024/1025 m is a choice.** The transition is gradual; Task 2 only covered the good zone, so the boundary is unchanged.

## How I used AI tools

I used AI assistance to structure the analysis, draft the plotting code and review the README. I used it to challenge my interpretation — for example, the search-window sensitivity, the near-field artifact, the far-field control and the quick-check gate (cold 0 bins, warm +36 bins) before the 1.5-million-estimate run — not to generate results. Every number in this README was produced by the scripts in this repository and re-run against the HDF5. I checked the cold/warm instants, the invalid block, the per-zone agreement table, the spatial correlation and the time-axis labels independently.

## Appendix — constants and reproduction

| Constant              | Value                                                                 |
| --------------------- | --------------------------------------------------------------------- |
| Data cube             | `(502, 3041, 1884)` = frequency × time × position                     |
| Frequency bins        | 502                                                                   |
| Estimate window       | ±75 bins (Task 1 and Task 2)                                          |
| Display window        | ±200 bins (Figure 1 only)                                             |
| Quality threshold     | r ≥ 0.3, shift not pinned at ±75                                      |
| FFT length            | 1024                                                                  |
| Good zone             | indices 142–644, 522–1024 m (503 positions)                           |
| Cold instant          | index 1981, 2026-09-19 07:15:31 WEST, 18.57 °C                        |
| Warm instant          | index 2702, 2026-09-19 18:39:05 WEST, 25.43 °C                        |
| Time step             | median 57 s (54–60 s), 3041 samples, 47.99 h                          |
| At-limit estimates    | 0.02% of the good zone                                                |

Reproduction from the repository root:

```
py -3 scripts/01_understand_data.py
py -3 scripts/02_what_fiber_doing.py --full
```

The full run regenerates `results/shift.npz` (11.7 MB, not versioned) with `shift`, `r_peak`, `r_zero`, `at_limit`, `usable`, `shift_med`, `n_usable`, `times`, `positions`, `position_m`, `electrical`, `t_cold` and `t_warm`, plus the three Task 2 figures.
