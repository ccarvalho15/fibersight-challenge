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

