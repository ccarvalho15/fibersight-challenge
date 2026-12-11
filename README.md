# FiberSight challenge

## How to run

Requirements: Python 3.13 with `h5py`, `numpy`, `scipy`, `pandas` and `matplotlib`.

Place `challenge_main.hdf5` in `data/` (the file is not committed). From the repository root run:

    py -3 scripts/01_understand_data.py

The script prints the file inventory and the per-axis checks, and writes three figures to `figures/`: `axis_time.png`, `axis_position.png` and `axis_frequency_heatmap.png`. Each axis function calls `plt.show()`; close the window to let the script continue.

## Task 1 – Understanding the data

This section describes the structure of the raw HDF5 file and verifies, axis by axis, what each dimension of the data cube represents.

**Scripts**

| Script                  | Purpose                                                        |
| ----------------------- | -------------------------------------------------------------- |
| `01_understand_data.py` | Entry point: file inventory and calls to the three axis checks |
| `axis/time.py`          | Axis 1 – time checks                                           |
| `axis/position.py`      | Axis 2 – position checks (invalid zones, spatial correlation)  |
| `axis/frequency.py`     | Axis 0 – spectral shift between cold and warm instants         |

---

### 1.1 File structure

The raw HDF5 file is excluded from the repository by `.gitignore`. The inventory was produced with `h5py` without loading the full cube into memory.

The root group has **no attributes**, so the file provides no file-level metadata (units, sampling rate, start time, calibration, acquisition configuration):

```python
with h5py.File(path, "r") as f:
    print("Root attributes:", dict(f.attrs))  # Root attributes: {}
```

The only metadata is a `status` attribute on three of the four datasets.

| Dataset                 | Shape               | Dtype     | Chunks          | Compression | Attributes         |
| ----------------------- | ------------------- | --------- | --------------- | ----------- | ------------------ |
| `Electrical/Electrical` | `(1, 3041)`         | `float32` | `(1, 1024)`     | `None`      | `None`             |
| `Electrical/Timestamps` | `(1, 3041)`         | `float64` | `(1, 1024)`     | `None`      | `status=streaming` |
| `Trace/POINTS_380:2264` | `(502, 3041, 1884)` | `float32` | `(16, 32, 157)` | `None`      | `status=completed` |
| `Trace/Timestamps`      | `(1, 3041)`         | `float64` | `(1, 1024)`     | `None`      | `status=completed` |

#### Interpretation of each dataset

| Dataset                 | Content                             | Notes                                                                                                |
| ----------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | One value per instant (3041 values) | Electrical sensor, most likely temperature in °C _(inferred; units not stored)_                      |
| `Electrical/Timestamps` | One timestamp per instant           | `status=streaming`: the electrical acquisition may still have been running when the file was written |
| `Trace/POINTS_380:2264` | 3-axis data cube                    | See [section 1.2](#12-axes-of-the-data-cube)                                                         |
| `Trace/Timestamps`      | One timestamp per instant           | Same time base as `Electrical/Timestamps` (_verified_, see [section 1.2.1](#121-axis-1--time))       |

The `streaming` status is worth keeping in mind: the first samples look regular and the length matches `Trace/Timestamps` (3041), and the two time bases are identical ([section 1.2.1](#121-axis-1--time)). However, the values of `Electrical/Electrical` themselves have not yet been checked for completeness or NaNs.

The streaming status means the electrical acquisition may still have been running when the file was written. The series is nevertheless complete: 3041 values, no NaNs, ranging from 18.57 to 25.43. The units are not stored, but the range is consistent with °C.

The _corner_ is a small block read from the start of every dimension (up to 5 values per axis). It is a quick preview of values and layout, read without loading the full dataset.

| Dataset                 | Corner (first 5 elements)                                                                | Interpretation                                                                                                          |
| ----------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `22.45`, `22.45`, `22.49`, `22.66`, `22.35`                                              | Consistent with temperature in °C _(inferred)_                                                                          |
| `Electrical/Timestamps` | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                                                                      |
| `Trace/POINTS_380:2264` | First values: `71.5`, `72.25`, `71.0`, `71.75`, `71.0`                                   | Roughly constant level (~71) with small noise; units not stored. Only a corner, so not representative of the whole cube |
| `Trace/Timestamps`      | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                                                                      |

The `Timestamps` values are `float64` numbers of the order of `1.79e9`. From that order of magnitude they are interpreted as Unix epoch time in **seconds**. They are converted with `pandas` and shown in `Europe/Lisbon` time (display only):

```python
import pandas as pd

if name.endswith("Timestamps"):
    flat = np.ravel(sample)
    dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon")
    print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())
```

| Corner | Unix epoch       | Datetime (Europe/Lisbon) |
| ------ | ---------------- | ------------------------ |
| First  | `1.78968603e+09` | `2026-09-18 00:00:27`    |
| Second | `1.78968608e+09` | `2026-09-18 00:01:24`    |
| Third  | `1.78968614e+09` | `2026-09-18 00:02:21`    |
| Fourth | `1.78968620e+09` | `2026-09-18 00:03:18`    |
| Fifth  | `1.78968626e+09` | `2026-09-18 00:04:15`    |

---

### 1.2 Axes of the data cube

`Trace/POINTS_380:2264` has shape `(502, 3041, 1884)`. The three axes are interpreted as follows:

| Axis | Size | Hypothesis                                              | Evidence                                                                                        | Status                                                       |
| ---- | ---- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| 0    | 502  | **Frequency** (spectral bins)                           | By elimination, and the challenge PDF says the spectrum of each point shifts along frequency    | Inferred; checked in [section 1.2.3](#123-axis-0--frequency) |
| 1    | 3041 | **Time**                                                | 3041 is the length of both `Timestamps` vectors                                                 | Verified ([section 1.2.1](#121-axis-1--time))                |
| 2    | 1884 | **Position** along the fiber, 380 m to 2264 m, 1 m step | The dataset name `POINTS_380:2264` gives the half-open range [380, 2264), and 2264 − 380 = 1884 | Range verified by name; 1 m step inferred                    |

---

#### 1.2.1 Axis 1 – Time

_(output of `axis_time`)_

| Check                                                 | Result                     |
| ----------------------------------------------------- | -------------------------- |
| Strictly increasing timestamps                        | TRUE                       |
| No duplicate timestamps                               | TRUE (3041 unique of 3041) |
| NaN in `Trace/Timestamps` and `Electrical/Timestamps` | None                       |
| `Trace` and `Electrical` time bases are identical     | TRUE                       |
| Cube axis 1 length equals number of timestamps        | TRUE                       |
| Large gaps (dt > 1.5 × median)                        | 0                          |

Sampling interval:

| min  | median | mean    | max  | std    |
| ---- | ------ | ------- | ---- | ------ |
| 54 s | 57 s   | 56.83 s | 60 s | 0.48 s |

Time range (Europe/Lisbon):

| Start                        | End                          | Duration |
| ---------------------------- | ---------------------------- | -------- |
| 2026-09-18 00:00:27 (+01:00) | 2026-09-19 23:59:45 (+01:00) | 47.99 h  |

<p align="center">
    <img src="figures/axis_time.png" alt="Histogram of sampling intervals; median 57 s, no gaps" width="400" />
</p>
<p align="center">
    <em>Figure 1 — Time axis. Distribution of intervals between consecutive timestamps (n = 3,040). The acquisition is about one sample per minute over 47.99 h (median 57 s, mean 56.8 s, range 54–60 s). There are no gaps > 1.5× the median, and the `Trace` and `Electrical` time bases are identical.</em>
</p>

**Conclusion:** axis 1 is time, with roughly one acquisition per minute over 48 hours and no gaps. The sampling is nearly regular but not perfectly uniform (54–60 s).

---

#### 1.2.2 Axis 2 – Position

_(output of `axis_position`, using the coldest instant of the electrical signal)_

Positions are flagged as invalid when they are constant (zero standard deviation across frequency) or saturated (more than 99 % of the bins equal to the maximum value).

| Category          | Count        | Index blocks | Position (m) |
| ----------------- | ------------ | ------------ | ------------ |
| Constant (dead)   | 100          | (42, 141)    | 422–521      |
| Saturated         | 102          | (40, 141)    | 420–521      |
| **Invalid total** | 102          | (40, 141)    | **420–521**  |
| Valid             | 1782 of 1884 | –            | –            |

The cause of the saturated block (covered fiber, connector, ADC saturation) is not known _(inferred, to be confirmed)_.

**Largest continuous valid segment:** indices 142–1883, i.e. **522–2263 m**. The short valid stretch at 380–419 m (indices 0–39) is smaller and is not used.

The spatial correlation decay with distance is evaluated on this segment (after removing the mean profile per frequency) for lags of 1, 2, 5, 10, 20, 50, 100 and 500 positions, with a permutation baseline for comparison.

##### Zones used in the analysis

| Zone (m)  | Index range | Meaning                                  |
| --------- | ----------- | ---------------------------------------- |
| 380–419   | 0–39        | Valid but short segment at the start     |
| 420–521   | 40–141      | Invalid / saturated block (cold instant) |
| 522–1024  | 142–644     | Valid, "good" zone                       |
| 1025–2263 | 645–1883    | Valid, "far" zone (lower confidence)     |

At the warm extreme the saturated block retreats to **420–501 m**: positions 502–521 m are valid at the warm instant but saturated at the cold instant. The cold mask is therefore the union of the invalid positions across both instants, and it is the one used for the cold→warm comparison.

<p align="center">
    <img src="figures/axis_position.png" alt="Position quality: mean level, spectral contrast and saturation flag along the fibre" width="900" />
</p>
<p align="center"><em>Figure 2 — Position axis and trust map at the cold instant. Top: mean over the 502 frequency bins. Middle: spectral contrast (standard deviation over frequency). Bottom: saturation flag (100% = more than 99% of bins at the global maximum). The 420–521 m block (102 positions) is invalid at the cold instant and is excluded. The 380–419 m near field has low contrast and is not used. The largest valid segment is 522–2263 m; 1025–2263 m is lower confidence because the contrast falls.</em></p>

---

#### 1.2.3 Axis 0 – Frequency

Each position has a 502-sample spectrum. The third axis is frequency: when the fibre environment changes, the spectrum shifts along it. To measure that shift, I used the **cold spectrum of each position as the reference** (2026-09-19 07:15, 18.57 °C) and correlated it with the warm spectrum of the **same position** (18:39, 25.43 °C), searching lags of ±75 bins (Figure 3). Lag 0 means no shift — the warm spectrum exactly where the cold one was; a positive lag means the warm spectral features sit at higher bin indices.

<p align="center">
    <img src="figures/axis_frequency_heatmap.png" alt="Cold-to-warm correlation surface; ridge at +36 bins in 522–1024 m" width="900" />
</p>
<p align="center"><em>Figure 3 — Frequency axis and cold→warm shift. Correlation surface: x = position, y = candidate lag, colour = Pearson r between the cold spectrum and the warm spectrum of the same position. The white line is the best lag per position (shown where r ≥ 0.25); grey is the invalid 420–521 m block. In 522–1024 m the ridge is continuous at +36 bins; the near-field ridge is broad and reaches the −75 search limit, and beyond 1025 m there is no coherent ridge. The heatmap displays ±200 bins to show the far-field pile-up; the estimate uses ±75.</em></p>

In 522–1024 m the correlation has a clear, spatially coherent peak at **+36 bins** (median). 64% of the 503 positions lie within ±5 bins of that median and 89% within ±10; the correlation at zero shift is ≈0 (median −0.010), so the peak comes from the shift, not from the spectral shape. The near field (380–419 m) has a flatter spectrum and 12.5% of its positions sit at the −75 search limit, so it is not used. Beyond 1025 m the peak broadens and the correlation falls to the control level (0.173 vs 0.175), so the shift there is not interpreted as temperature.

| Zone (m)  |    n | Median shift (bins) | Within ±5 bins | Within ±10 bins |  Median r |   r > 0.3 | At ±75 limit |
| --------- | ---: | ------------------: | -------------: | --------------: | --------: | --------: | -----------: |
| 380–419   |   40 |               −66.5 |          32.5% |           77.5% |     0.318 |     82.5% |        12.5% |
| 522–1024  |  503 |           **+36.0** |      **64.4%** |       **88.7%** | **0.298** | **48.7%** |     **0.0%** |
| 1025–2263 | 1239 |               −35.0 |          10.4% |           20.0% |     0.173 |      1.6% |         4.6% |

_Within ±5 bins_ is the fraction of positions whose best lag is within ±5 bins of the zone median; it is a simple agreement measure, not a significance test. Positions at the ±75 limit are censored, not measured. The 420–521 m block has no valid positions at the cold instant, so it does not appear in the table.

The unit is bins: the file stores no frequency calibration, so I do not convert to Hz. The +36 bins for ΔT = 6.86 °C is the apparent sensitivity used in Task 2 (~5.2 bins/°C, from one cold/warm pair).

### 1.3 What I trust / what I will use in Task 2

The table below is the bridge to Task 2: what I use, the evidence, and how much I trust it.

| Item           | What I use                      | Evidence                              | Confidence              |
| -------------- | ------------------------------- | ------------------------------------- | ----------------------- |
| Time axis      | 3,041 samples, ~57 s, 48 h      | Figure 1; timestamp checks            | High                    |
| Position axis  | 380–2263 m, 1 m step (inferred) | Dataset name; spatial r = 0.40 at 1 m | Medium (step inferred)  |
| Invalid zone   | 420–521 m excluded              | Figure 2; 102 positions               | High                    |
| Near field     | 380–419 m not used              | Contrast ~1.5; shift near ±75         | High (not usable)       |
| Good zone      | 522–1024 m                      | Contrast ~10; +36 bins; 64% within ±5 | High                    |
| Far field      | 1025–2263 m, lower confidence   | Contrast falls; r ≈ control           | Low                     |
| Frequency axis | Confirmed                       | Coherent +36-bin shift                | High in good zone       |
| Shift unit     | Bins                            | No frequency calibration stored       | —                       |
| Temperature    | Electrical sensor, °C inferred  | No NaNs; 18.57–25.43                  | Medium (units inferred) |

For Task 2 I will use the good zone (522–1024 m), the cold instant as the reference, and the same ±75-bin search. I will mask estimates with r < 0.3 or at the search limit. The near field and the invalid block are excluded; the far field is reported but not interpreted.

The full list of limitations is in [What I don't trust](#what-i-dont-trust).

**Open points**

- Confirm the 1 m position step and the cause of the 420–521 m saturation.
- Refine the good/far boundary (1024/1025 m) in Task 2 with the data.
- The frequency calibration and the trace units are not stored; shifts remain in bins.

## Task 2 — What is the fiber doing?

### 2.1 Method

For each valid position in 522–1024 m, use the cold spectrum as the reference
and estimate the shift of every later spectrum with the same ±75-bin
correlation, storing `shift(t, z)` and `r(t, z)`. Mask estimates with r < 0.3 or
at the search limit.

### 2.2 Shift over time and along the fiber

_Results to be added: heatmap of `shift(t, z)` and the good-zone median shift vs time._

### 2.3 Segments that behave differently

_Results to be added: segments from the spatial coherence of `shift(t, z)`; report start/end and confidence._

### 2.4 Comparison with the temperature sensor

_Results to be added: good-zone median shift vs electrical temperature; correlation, lag and linear fit._

### 2.5 What the sensor can and cannot tell

The sensor is a single point, so it can validate the temporal trend and the order
of magnitude of the response, but not the spatial distribution, the absolute
frequency calibration, or the separation of temperature and strain.

## What I don't trust

- **The 1 m position step** is inferred from the dataset name, not independently verified.
- **The cause of the 420–521 m saturation** is unknown. I exclude the block, but I cannot say whether it is a connector, covered fibre or ADC saturation.
- **The frequency calibration is not stored.** All shifts are in bins; I cannot convert them to Hz or to an absolute temperature.
- **The near-field and far-field shifts are not physical.** The near field has low spectral contrast and its best lag reaches the −75 search limit; the far field has r ≈ control (0.173 vs 0.175) and no coherent ridge.
- **The 0.3 correlation threshold is heuristic**, not a significance test.
- **The cold/warm pair is 11.4 h apart**, not a controlled step. Strain, drift or a change in the interrogation system may contribute to the +36 bins.
- **The electrical sensor is a single point.** It can validate the temporal trend in Task 2, not the spatial distribution of temperature.
- **The good/far boundary at 1024/1025 m is a choice.** The transition is gradual; Task 2 should refine it with data.

## How I used AI tools

I used AI assistance to structure the analysis, draft the plotting code and review the README. I used it to challenge my interpretation — for example, the search-window sensitivity, the near-field artifact and the far-field control — not to generate results. Every number in this README was produced by the scripts in this repository and re-run against the HDF5. I checked the cold/warm instants, the invalid block, the per-zone agreement table and the spatial correlation independently.
