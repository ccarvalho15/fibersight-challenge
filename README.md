# 1. Task 1 - Understanding the data

## 1.1 File structure

The raw HDF5 file is excluded from the repository by `.gitignore`. The inventory below was produced with `h5py` without loading the full cube into memory.

### 1.1.1 Root attributes and metadata availability

The root group of the HDF5 file has no attributes:

```python
with h5py.File(path, "r") as f:
        print("Root attributes:", dict(f.attrs)) # Root attributes: {}
```

This means the file does not provide file-level metadata such as units, sampling rate, start time, calibration, or acquisition configurations at the root level.

### 1.1.2 Datasets, shapes, dtypes and attributes

The only metadata in the file is a `status` attribute in three of the four datasets.

| Dataset                 | Shape               | Dtype     | Chuncks         | Compression | Attributes         |
| ----------------------- | ------------------- | --------- | --------------- | ----------- | ------------------ |
| `Electrical/Electrical` | `(1, 3041)`         | `float32` | `(1, 1024)`     | `None`      | `None`             |
| `Electrical/Timestamps` | `(1, 3041)`         | `float64` | `(1, 1024)`     | `None`      | `status=streaming` |
| `Trace/POINTS_380:2264` | `(502, 3041, 1884)` | `float32` | `(16, 32, 157)` | `None`      | `status=completed` |
| `Trace/Timestamps`      | `(1, 3041)`         | `float64` | `(1, 1024)`     | `None`      | `status=completed` |

Despite being `streaming`, there is no evidence of missing samples in the stored range. 

To decode the shape of `Trace/POINTS_380:2264`, we can see there are 1884 position samples, labelled by the half-open range [380, 2264). 3041 corresponds to the length of `Trace/Timestamps`, i.e., time. Given that this is a fiber trace, the remaining dimension (502) is likely spectral, which should be analyzed for verification.

### 1.1.3 Timestamp format

The `corner` printed for each dataset is a small block read from the start of every dimension to check the values and the layout of the data, without loading the full dataset into memory.

For `.../Timestamps`, the raw corner values are `float64` numbers of the order of `1.79e9`. These are Unix epoch timestamps, i.e. seconds elapsed since 1970-01-01 00:00:00 UTC. So, the corner of every dataset whose name ends with `Timestamps` is converted to a datetime with `pandas`: The stored data is not modified. All other datasets are printed unchanged.

```python
if name.endswith("Timestamps"):
            flat = np.ravel(sample)
            dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon")
            print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())
        else:
            print("  corner:", sample)
```

