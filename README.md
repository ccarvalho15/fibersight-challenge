# Task 1 – Understanding the data

This section describes the structure of the raw HDF5 file and verifies, axis by axis, what each dimension of the data cube represents.

**Scripts**

| Script                  | Purpose                                                        |
| ----------------------- | -------------------------------------------------------------- |
| `01_understand_data.py` | Entry point: file inventory and calls to the three axis checks |
| `axis/time.py`          | Axis 1 – time checks                                           |
| `axis/position.py`      | Axis 2 – position checks (invalid zones, spatial correlation)  |
| `axis/frequency.py`     | Axis 0 – spectral shift between cold and warm instants         |

---

## 1.1 File structure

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

### Interpretation of each dataset

| Dataset                 | Content                             | Notes                                                                                                |
| ----------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | One value per instant (3041 values) | Electrical sensor, most likely temperature in °C _(inferred; units not stored)_                      |
| `Electrical/Timestamps` | One timestamp per instant           | `status=streaming`: the electrical acquisition may still have been running when the file was written |
| `Trace/POINTS_380:2264` | 3-axis data cube                    | See [section 1.2](#12-axes-of-the-data-cube)                                                         |
| `Trace/Timestamps`      | One timestamp per instant           | Same time base as `Electrical/Timestamps` (_verified_, see [section 1.3](#13-axis-1--time))          |

The `streaming` status is worth keeping in mind: the first samples look regular and the length matches `Trace/Timestamps` (3041), and the two time bases are identical ([section 1.3](#14-axis-1--time)). However, the values of `Electrical/Electrical` themselves have not yet been checked for completeness or NaNs.

The _corner_ is a small block read from the start of every dimension (up to 5 values per axis). It is a quick preview of values and layout, read without loading the full dataset.

| Dataset                 | Corner (first 5 elements)                                                                | Interpretation                                                                                                          |
| ----------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `Electrical/Electrical` | `22.45`, `22.45`, `22.49`, `22.66`, `22.35`                                              | Consistent with temperature in °C _(inferred)_                                                                          |
| `Electrical/Timestamps` | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                                                                      |
| `Trace/POINTS_380:2264` | See `output.txt`                                                                                      | Roughly constant level (~71) with small noise; units not stored. Only a corner, so not representative of the whole cube |
| `Trace/Timestamps`      | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                                             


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

## 1.2 Axes of the data cube

`Trace/POINTS_380:2264` has shape `(502, 3041, 1884)`. The three axes are interpreted as follows:

| Axis | Size | Hypothesis                                              | Evidence                                                                                        | Status                                    |
| ---- | ---- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------- |
| 0    | 502  | **Frequency** (spectral bins)                           | By elimination, and the challenge PDF says the spectrum of each point shifts along frequency    | Inferred; checked in 1.6                  |
| 1    | 3041 | **Time**                                                | 3041 is the length of both `Timestamps` vectors                                                 | Verified ([section 1.4](#14-axis-1--time))                            |
| 2    | 1884 | **Position** along the fiber, 380 m to 2264 m, 1 m step | The dataset name `POINTS_380:2264` gives the half-open range [380, 2264), and 2264 − 380 = 1884 | Range verified by name; 1 m step inferred |

---

### 1.2.1 Axis 1 – Time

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
    <img src="figures/axis_time.png" alt="Sampling Interval Distribution" width="400" />
</p>

**Conclusion:** axis 1 is time, with roughly one acquisition per minute over 48 hours and no gaps. The sampling is nearly regular but not perfectly uniform (54–60 s).

---

### 1.2.2 Axis 2 – Position

_(output of `axis_position`, using the coldest instant of the electrical signal)_

Positions are flagged as invalid when they are constant (zero standard deviation across frequency) or saturated (more than 99 % of the bins equal to the maximum value).

| Category          | Count        | Index blocks | Position (m) |
| ----------------- | ------------ | ------------ | ------------ |
| Constant (dead)   | 100          | (42, 141)    | 422–521      |
| Saturated         | 102          | (40, 141)    | 420–521      |
| **Invalid total** | 102          | (40, 141)    | **420–521**  |
| Valid             | 1782 of 1884 | –            | –            |

The cause of the saturated block (covered fibre, connector, ADC saturation) is not known _(inferred, to be confirmed)_.

**Largest continuous valid segment:** indices 142–1883, i.e. **522–2263 m**. The short valid stretch at 380–419 m (indices 0–39) is smaller and is not used.

The spatial correlation decay with distance is evaluated on this segment (after removing the mean profile per frequency) for lags of 1, 2, 5, 10, 20, 50, 100 and 500 positions, with a permutation baseline for comparison.

### Zones used in the analysis

| Zone (m) | Index range | Meaning                              |
| -------- | ----------- | ------------------------------------ |
| 380–420  | 0–40        | Valid but short segment at the start |
| 420–521  | 40–142      | Invalid / saturated block            |
| 521–950  | 142–570     | Valid, "good" zone                   |
| 950–2263 | 570–1884    | Valid, "far" zone                    |

---

### 1.2.3 Axis 0 – Frequency

_(function `axis_frequency`; results to be added)_

Method: take the spectrum of every position at the coldest and at the warmest instant of the electrical signal, and cross-correlate them (mean removed, normalised, shifts limited to ±200 bins). The shift with the highest correlation is the estimated spectral shift, and the correlation at that shift (Pearson r) measures its quality.

If axis 0 really is frequency, the spectrum should show a **coherent shift** between cold and warm that is consistent along the fibre. The checks are:

1. Sample positions (idx 100, 300, 800, 1400): best shift and r.
2. Best shift and r for every position, summarised per zone (median shift, IQR, median r, fraction with r > 0.3, fraction within ±100 bins).
3. Controls on the "good" and "far" zones: correlation with no shift vs. best shift vs. a shuffled spectrum. The shift is meaningful only if it clearly beats both.

| Zone     | Typical shift (bins) | IQR | Median r | r > 0.3 | Within ±100 |
| -------- | -------------------- | --- | -------- | ------- | ----------- |
| 380–420  | –                    | –   | –        | –       | –           |
| 420–521  | –                    | –   | –        | –       | –           |
| 521–950  | –                    | –   | –        | –       | –           |
| 950–2263 | –                    | –   | –        | –       | –           |

---

## 1.3 Summary and open points

| Item              | Conclusion                                                                    |
| ----------------- | ----------------------------------------------------------------------------- |
| Cube layout       | `(frequency 502, time 3041, position 1884)`                                   |
| Time              | 48 h, about 57 s per sample, no gaps _(verified)_                             |
| Position          | 380–2263 m; 420–521 m is saturated; usable segment is 522–2263 m _(verified)_ |
| Frequency         | Spectral axis, to be confirmed by the cold/warm shift analysis _(inferred)_   |
| Electrical signal | Probably temperature in °C _(inferred)_                                       |

Open points:

- Fill in the corner of `Trace/POINTS_380:2264` and the frequency results (section 1.6).
- Check the values of `Electrical/Electrical` for NaNs or an incomplete acquisition, given `status=streaming`.
- Confirm the 1 m position step and the cause of the saturated block.
- Units of the trace and electrical data are not stored in the file.
