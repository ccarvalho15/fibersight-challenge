# FiberSight challenge

Analysis of a distributed fiber-sensing data cube (frequency x time x position) recorded over 48 hours together with an electrical (temperature-like) sensor.

## 1. How to run

### 1.1 Requirements

Python 3.13 with `h5py`, `numpy`, `scipy`, `pandas` and `matplotlib`.

### 1.2 Data

Place `challenge_main.hdf5` in `data/`. The file is excluded from the repository by `.gitignore`.

### 1.3 Commands

From the repository root:

```
py -3 scripts/01_understand_data.py
py -3 scripts/02_what_fiber_doing.py --recompute          # first run: builds results/shift.npz
py -3 scripts/02_what_fiber_doing.py                      # later runs: reuses the good-zone cache
py -3 scripts/02_what_fiber_doing.py --full --recompute   # full-fiber screening: builds results/shift_full.npz
py -3 scripts/02_what_fiber_doing.py --full               # later runs: reuses the full-fiber cache
```

| Script                          | Task   | Output                                                                                                              |
| ------------------------------- | ------ | ------------------------------------------------------------------------------------------------------------------- |
| `01_understand_data.py`         | Task 1 | Prints the file inventory and per-axis checks; writes `axis_time.png`, `axis_position.png`, `axis_frequency_heatmap.png` to `figures/` |
| `02_what_fiber_doing.py`        | Task 2 | Loads `results/shift.npz` by default or recomputes it with `--recompute`; prints Stages 2–5 and writes `figures/temperature_map.png`. With `--full`, screens every valid position against the sensor before running the same Stages 2–5 on the good zone |

In Task 1, the figures are saved as the script runs, but they are only displayed together at the end of the run; close the windows to finish the script. Task 2 writes `figures/temperature_map.png` at the end of Stage 5 and also displays it; close the window to finish the run.

### 1.4 Repository layout

```
data/       raw HDF5 file (not versioned)
scripts/    01_understand_data.py, 02_what_fiber_doing.py, config.py
            axis/ (Task 1 modules), fiber/ (Task 2 modules)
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

Task 2 estimates the spectral shift of every position in the good zone at every instant and converts it to an inferred temperature. The single figure shows that field over the 48 h record; the text below summarises the response against the sensor, the spatial coherence and the limits of the pure-shift model.

### 3.1 Method

For every position in 522–1024 m (503 positions) and every instant (3041 samples, ~57 s), the current spectrum was cross-correlated with the **cold spectrum of the same position** (2026-09-19 07:15:31, 18.57 °C). The search window was $\pm$ 75 bins, the same as in Task 1. The normalized cross-correlation (Pearson r at each lag) was computed by FFT; the lag of its maximum is `shift(t, z)` and the correlation at that lag is `r(t, z)`. Lag 0 means no shift; positive means the current spectral features sit at higher bin indices than the cold reference.

An estimate is used only when `r ≥ 0.3` and the shift is not pinned at the $\pm$ 75 boundary. The threshold is heuristic, not a significance test. The full run takes about 1.5 min and writes `results/shift.npz` with the shift field, `r_peak`, the at-limit mask, the sensor series, the time and position axes, and the cold/warm indices.

**Sanity checks.** A low-resolution pass (52 positions × 307 times) was run first: cold 0 bins / r = 1.000, warm +37 bins / r = 0.286. The full run reproduces the cold check and gives **cold 0 bins / r = 1.000** and **warm +36.0 bins / median r = 0.298**, matching Task 1. The median number of usable positions is 465 of 503 per instant (minimum 219, near the warm maximum); 86.0% of all position-time estimates pass the mask; only 0.02% sit at the $\pm$ 75 limit. All 503 positions have at least 200 usable instants except 522 m (85), which is treated as an edge.

### 3.2 Inferred temperature over time and along the fiber

<p align="center">
    <img src="figures/temperature_map.png" alt="Inferred temperature along the good zone over 48 h" width="950" />
</p>
<p align="center"><em>Figure 4 — Task 2. Top: electrical sensor (measured, shown as an independent reference). Bottom: temperature inferred from the spectral shift as T_cold + shift / (5.33 bins/°C). All estimates are shown; a 9-position median is applied only for display. Dashed lines mark the cold reference and warm peak.</em></p>

The good zone moves as one block. At the cold reference the inferred temperature equals the sensor value by construction; during the two warm afternoons the median shift reaches +36 bins, about +6.8 °C, and the whole segment moves together. The two diurnal cycles repeat with the same shape, and no position stays behind or jumps independently. The transitions take a few hours and the field is smooth in both time and position.

The correlation at the best shift sets the limit of the pure-shift model. It is 1 at the reference (by construction), 0.67 at the first cold minimum (18.6 °C), and 0.30 at the warm maximum; among usable estimates the overall median is 0.46. The per-instant median `r` decreases with temperature (r = −0.93 against the sensor): shifting the cold spectrum reproduces the **position** of the spectral features very well, but only part of their **shape**, and the mismatch grows as the temperature moves away from the reference.

The map shows all estimates, but the quantitative medians use only `r ≥ 0.3` and exclude shifts pinned at ±75 bins. The mask is not driving the +36 result. At the warm maximum it keeps 245 of 503 positions (49%), yet the median shift there is still +36 bins; over all positions it is also +36 bins. A low `r` at the warm extreme means the spectrum has changed shape relative to the cold reference, not that the shift is wrong. Shifts are censored only when they reach ±75 bins.

### 3.3 Comparison with the temperature sensor

The median shift follows the sensor over both cycles: **r = 0.966** (n = 3041), slope **5.33 bins/°C**, apparent lag **+48 min** (cross-correlation within $\pm$ 2 h; positive means the shift lags the sensor). The two days overlap, so the response is repeatable; the residual spread around the fit is ~3 bins (std), and the two days form a narrow hysteresis loop rather than a single-valued curve.

The sensitivity is consistent with the cold/warm pair: 36 bins / 6.86 °C = 5.25 bins/°C, versus 5.33 bins/°C from the full record. The lag is **apparent**: the fiber/cable may respond more slowly than the electrical sensor, the sensor may be closer to the heat source, or both. The data cannot separate these effects.

### 3.4 Segments that behave differently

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

These block differences are descriptive. The per-position sensitivities oscillate on a scale of ~10–20 m, and the 50 m blocks were chosen for display, not by a change-point test. The data support **one continuous sensing zone** with a slightly non-uniform response, not separate segments with different behaviour.

### 3.5 Why the zones behave differently

The four zones differ in what the spectra look like and in how well the shift can be measured. The table pairs the observed signature with the explanation I find most likely; the explanations are hypotheses, not measurements.

| Zone | What the data show | Why I think it happens | How I would test it |
| --- | --- | --- | --- |
| 380–419 m | Contrast ~1.5; median shift −66.5 bins; 12.5% pinned at −75 | A launch or connector region, or a different fiber section. There is too little spectral structure to track, and the shift sits at the search edge | OTDR; inspect the connector and launch; repeat with a different launch |
| 420–521 m | Saturated at the cold instant; retreats to 420–501 m at the warm instant | A strong reflection or a covered section driving the ADC to its limit. The retreat with temperature suggests the optical level itself changes with temperature | Raw ADC histogram; a known attenuator; connector inspection; compare the cold and warm saturation thresholds |
| 522–1024 m | High contrast; +36 bins; r = 0.966 with the sensor; coherent across positions | A well-coupled, uniform sensing section | An independent temperature reference; controlled heating/cooling steps |
| 1025–2263 m | r at the best shift ≈ control (0.173 vs 0.175); no coherent ridge; gradual transition | Lower SNR from attenuation, splices or bends, or a response that is not a pure translation (strain gradient, different fiber) | OTDR; signal amplitude vs position; the full-fiber shift over time |

The near field and the invalid block may be the same physical feature seen in two ways. The near field ends at 419 m, immediately before a 102-position block that is saturated at the cold instant. A strong reflector or a bad launch would explain both the low contrast before it and the saturation inside it. The data cannot distinguish a bad connector from a genuinely different fiber, so I treat the near field as unmeasured rather than as a cold section.

The good zone is the only section where the spectra have enough structure for the correlation to lock onto a shift, and where that shift is coherent across positions and tracks the sensor. That is consistent with a well-coupled section. The smooth 5.2–6.0 bins/°C variation along the zone could come from coating thickness, thermal coupling or local strain, but the per-position curves oscillate on a 10–20 m scale and the 50 m blocks were chosen for display. I therefore do not claim resolved sub-segments.

The far field is not “cold”; it is unmeasured. Its correlation at the best shift is indistinguishable from the control, and the transition from the good zone is gradual. That is more consistent with a loss of SNR than with a sharp change of fiber, but a strain gradient or a different fiber section would also produce it. The full-fiber shift and an OTDR trace would separate these explanations.

The practical consequence is that the zones differ mainly in signal quality, not necessarily in temperature. Only the good zone supports a temperature interpretation; the far field is not interpreted, and the invalid block is excluded. This is the distinction behind the trust map in section 2.4.

### 3.6 What the sensor can and cannot tell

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

## How I would test these

The list above says where the result could be wrong. The table below says how I would find out. These are proposed tests, not results: they add no new numbers, so every result in this README stands as reported.

| Uncertainty | How I would test it | What would change in the answer |
| --- | --- | --- |
| The 1 m position step | OTDR trace; splice and connector records; compare with the known fiber length | If the step is not 1 m, all positions in meters and the zone boundaries rescale |
| The 420–521 m saturation | Raw ADC histogram; a known attenuator; inspect the connector and launch; compare the saturation threshold at cold and warm | A connector reflection would make the block a physical feature; an ADC gain setting could make it recoverable |
| The missing frequency calibration | Ask for the interrogator's frequency axis or calibration certificate; apply a controlled temperature step and compare with the sensor | Bins become Hz and the inferred temperature becomes absolute instead of relative |
| The `r ≥ 0.3` threshold and the 49% usable fraction at the warm peak | Build a null distribution by shuffling positions and/or times; sweep the threshold; bootstrap the median shift | If the median moves with the threshold, the warm estimate is mask-dependent; if it is stable, the mask is not driving it |
| The +48 min lag | A controlled heating/cooling step with the sensor and the fiber side by side; fit the step response of both | If the lag disappears, it was sensor placement; if it remains, it is thermal inertia |
| The 5.33 bins/°C sensitivity | Repeat with an independent temperature reference (several calibrated probes or a distributed sensor) and on another day | If the slope changes, recalibrate; if it is stable, it is a local apparent sensitivity |
| Temperature versus strain | A strain-free reference fiber, two fibers with different coatings, or an independent Brillouin strain measurement | If strain is present, the pure-shift temperature interpretation fails and the shift must be decomposed |
| The pure-shift model and the residual shape change | Fit a model with broadening and amplitude changes, or correlate in sub-bands; compare the residuals | If broadening dominates at high temperature, the peak position remains usable but the temperature resolution is limited |
| The 50 m blocks and the 1024/1025 m boundary | A change-point test (e.g., PELT) with bootstrap; the full-fiber shift field with a moving window on r and on the within-±5 fraction | The data may support one continuous zone or resolved segments; a gradual transition would be reported as a boundary interval, not a line |
| The 11.4 h cold/warm pair and the single-point sensor | Use the full time series (already done) and a controlled step; add several sensors or a distributed reference | Drift would be corrected; a spatially varying temperature would show that one point is not representative |

The two tests that would change the interpretation most are a controlled temperature step (it separates lag, sensitivity and strain) and the full-fiber shift with a change-point test (it settles the 1024/1025 m boundary). Both are cheaper than repeating the 48 h acquisition.

## How I used AI tools

I used AI assistance to structure the analysis, draft the plotting code and review the README. I used it to challenge my interpretation — for example, the search-window sensitivity, the near-field artifact, the far-field control and the quick-check gate (cold 0 bins, warm +36 bins) before the 1.5-million-estimate run — not to generate results. Every number in this README was produced by the scripts in this repository and re-run against the HDF5. I checked the cold/warm instants, the invalid block, the per-zone agreement table, the spatial correlation and the time-axis labels independently.

