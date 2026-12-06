# 1. Task 1 - Understanding the data

## 1.1 File structure

The raw HDF5 file is excluded from the repository by `.gitignore`. The inventory was produced with `h5py` without loading the full cube into memory.

The root group of the HDF5 file has no attributes:

```python
with h5py.File(path, "r") as f:
        print("Root attributes:", dict(f.attrs)) # Root attributes: {}
```

This means the file does not provide file-level metadata such as units, sampling rate, start time, calibration, or acquisition configuration at the root level.
The only metadata in the file is a `status` attribute in three of the four datasets.

| Dataset                 | Shape             | Dtype     | Chunks        | Compression | Attributes         |
| ----------------------- | ----------------- | --------- | ------------- | ----------- | ------------------ |
| `Electrical/Electrical` | `(1,3041)`        | `float32` | `(1,1024)`    | `None`      | `None`             |
| `Electrical/Timestamps` | `(1,3041)`        | `float64` | `(1,1024)`    | `None`      | `status=streaming` |
| `Trace/POINTS_380:2264` | `(502,3041,1884)` | `float32` | `(16,32,157)` | `None`      | `status=completed` |
| `Trace/Timestamps`      | `(1,3041)`        | `float64` | `(1,1024)`    | `None`      | `status=completed` |

The `streaming` status of `Electrical/Timestamps` suggests that the electrical acquisition may still have been running when the file was written. The first samples look regular, and the dataset has the same length (3041) as `Trace/Timestamps`, but completeness cannot be judged from the corner alone; it must be verified later.

To decode the shape of `Trace/POINTS_380:2264`, we can see there are 1884 position samples, labelled by the half-open range [380, 2264). 3041 corresponds to the length of `Trace/Timestamps`, i.e., time. Given that this is a fiber trace, the remaining dimension (502) is likely spectral, which should be analyzed for verification.

The `corner` printed for each dataset is a small block read from the start of every dimension. It is a quick preview of the values and layout, read without loading the full dataset into memory.

| Dataset                 | Corner (first 5 elements)                                                                | Interpretation                                                          |
| ----------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| `Electrical/Electrical` | `22.45`, `22.45`, `22.49`, `22.66`, `22.35`                                              | consistent with a temperature record in °C (inferred, units not stored) |
| `Electrical/Timestamps` | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                      |
| `Trace/POINTS_380:2264` | `71.50`, `72.25`, `71.00`, `71.75`, `71.00`                                              | roughly constant level (~71) with small noise (units not stored)        |
| `Trace/Timestamps`      | `1.78968603e+09`, `1.78968608e+09`, `1.78968614e+09`, `1.78968620e+09`, `1.78968626e+09` | Unix epoch seconds                                                      |

For `.../Timestamps`, the raw corner values are `float64` numbers of the order of `1.79e9`. These are interpreted as Unix epoch timestamps in **seconds** - it was inferred from the order of magnitude. It is therefore converted to a datetime with `pandas` and displayed in `Europe/Lisbon` time (this is for display only).

```python
import pandas as pd
if name.endswith("Timestamps"):
            flat = np.ravel(sample)
            dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon")
            print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())
        else:
            print("  corner:", sample)
```

| Corner | Unix epoch timestamps | Datetime (Europe/Lisbon) |
| ------ | --------------------- | ------------------------ |
| First  | `1.78968603e+09`      | `2026-09-18 00:00:27`    |
| Second | `1.78968608e+09`      | `2026-09-18 00:01:24`    |
| Third  | `1.78968614e+09`      | `2026-09-18 00:02:21`    |
| Fourth | `1.78968620e+09`      | `2026-09-18 00:03:18`    |
| Fifth  | `1.78968626e+09`      | `2026-09-18 00:04:15`    |
