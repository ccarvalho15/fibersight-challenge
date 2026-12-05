### 1.1.1 Root attributes and metadata availability

The root group of the HDF5 file has no attributes:

```python
with h5py.File(path, "r") as f: 
        print("Root attributes:", dict(f.attrs)) # Root attributes : {}
```

This means the file does not provide file-level metadata such as units, sampling rate, start time, calibration, or acquisition configurations at the root level.

