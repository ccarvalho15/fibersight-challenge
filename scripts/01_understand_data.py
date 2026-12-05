# Purpose: inspect the structure of an HDF5 file without loading all the data.

import h5py  # to open HDF5 files
import numpy as np  # for numerical operations on arrays

def show_attributes(obj):  # function to print the attributes of an HDF5 object
    attrs = dict(obj.attrs)
    if attrs:
        print("Attributes: \n", attrs) 
    else:
        print("Attributes: (none)")
        
def main():
    path = r"data\\challenge_main.hdf5"
    with h5py.File(path, "r") as f: 
        print("Root attributes:", dict(f.attrs))  # show the attributes of the root group
        
if __name__ == "__main__":
    main()

## NÃO MOSTROU QUALQUER TIPO DE ROOT ATTRIBUTE