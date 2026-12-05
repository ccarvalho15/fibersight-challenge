# Purpose: inspect the structure of an HDF5 file without loading all the data.

import h5py  # to open HDF5 files
import numpy as np  # for numerical operations on arrays

def show_attributes(obj):  # function to print the attributes of an HDF5 object
    attrs = dict(obj.attrs)
    if attrs:
        print("Attributes: \n", attrs) 
    else:
        print("Attributes: (none)")
        
def show_dataset(name, obj):  # function for each object inside the file
    if not isinstance(obj, h5py.Dataset):  # if the object is not a dataset
        return
    
    print(f"\n{name}")  # print the dataset path
    print("  shape:", obj.shape)  # array dimensions
    print("  dtype:", obj.dtype)  # data type
    print("  chunks:", obj.chunks)  # how the data is split internally
    print("  compression:", obj.compression)  # compression algorithm, if any
    show_attributes(obj) 
    
    if obj.dtype.names:  # if has field names
        print("  columns:", obj.dtype.names)  # table-like, show the column names
    limit = 5  # maximum number of values to read per dimension
    slices = []  # slice per dimension
    for size in obj.shape:
        slices.append(slice(0, min(limit, size)))  # add a slice
    corner = tuple(slices)  # convert the list of slices into a tuple, as h5py expects
    
    try:  # try to run the following block
        sample = obj[corner]  # read only the corner of the dataset
        print("  corner:", sample)  # print the values that were read
    except Exception as e:
        print("  error reading corner:", e)


        
def main():
    path = r"data\\challenge_main.hdf5"
    with h5py.File(path, "r") as f: 
        print("Root attributes:", dict(f.attrs))  # show the attributes of the root group
        ## NÃO MOSTROU QUALQUER TIPO DE ROOT ATTRIBUTE ----------------------------------
        f.visititems(show_dataset)  # walk all groups and datasets and call show_dataset

        
if __name__ == "__main__":
    main()

