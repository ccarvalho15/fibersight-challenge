# Purpose: inspect the structure of an HDF5 file without loading all the data.

import h5py  # to open HDF5 files
import numpy as np  # for numerical operations on arrays
import pandas as pd


def show_attributes(obj):  # print the attributes (metadata) of an HDF5 object
    attrs = dict(obj.attrs)  # convert the attributes to a regular dictionary
    if attrs: 
        print("  attributes: ", attrs)
    else:
        print("  attributes: None")


def show_dataset(name, obj):  # called for each object inside the file
    if not isinstance(obj, h5py.Dataset):  # if the object is not a dataset
        return  # skip it and move on

    print(f"\n{name}")  # print the dataset path
    print("  shape:", obj.shape)  # array dimensions
    print("  dtype:", obj.dtype)  # data type
    print("  chunks:", obj.chunks)  # how the data is split internally into blocks
    print("  compression:", obj.compression)  # compression algorithm, if any
    show_attributes(obj)  # show the dataset attributes

    limit = 5  # maximum number of values to read per dimension
    slices = []  # one slice per dimension
    for size in obj.shape:
        slices.append(slice(0, min(limit, size)))  # read from the start up to 5 (or the size, if smaller)
    corner = tuple(slices)  # convert the list into a tuple, as h5py expects

    try:  # try to run the following block
        sample = obj[corner]  # read only the "corner" of the dataset
        if name.endswith("Timestamps"):
            flat = np.ravel(sample) # flatten
            dates = pd.to_datetime(flat, unit="s", utc=True).tz_convert("Europe/Lisbon") # epoch seconds to datetime (Lisbon time)
            print("  corner:", dates.strftime("%Y-%m-%d %H:%M:%S").tolist())  # só timestamps
        else:
            print("  corner:", sample)
    except Exception as e:
        print("  error reading corner:", e)





def main():
    path = r"data\challenge_main.hdf5"
    with h5py.File(path, "r") as f:  
        print("Root attributes:", dict(f.attrs))  # attributes of the root group
        f.visititems(show_dataset)  # walk all groups and datasets

        


if __name__ == "__main__": 
    main()