import h5py  # to open HDF5 files
import numpy as np  # for numerical operations on arrays
import pandas as pd

from axis.time import axis_time
from axis.position import axis_position
from axis.frequency import axis_frequency
from config import PATH
from common import title


def show_information(name, obj):
    if not isinstance(obj, h5py.Dataset):  # if the object is not a dataset
        return  # skip it and move on

    print(f"\nDataset: {name}")  # print the dataset path
    print(f"  shape:       {obj.shape}")  # array dimensions
    print(f"  dtype:       {obj.dtype}")  # data type
    print(
        f"  chunks:      {obj.chunks}"
    )  # how the data is split internally into blocks
    print(f"  compression: {obj.compression}")  # compression algorithm, if any
    print(f"  attributes:  {dict(obj.attrs)}")  # attributes

    limit = 5  # maximum number of values to read per dimension
    slices = []  # one slice per dimension
    for size in obj.shape:
        slices.append(
            slice(0, min(limit, size))
        )  # read from the start up to 5 (or the size, if smaller)
    corner = tuple(slices)  # convert the list into a tuple, as h5py expects

    try:  # try to run the following block
        sample = obj[corner]  # read only the "corner" of the dataset
        if name.endswith("Timestamps"):
            dates = pd.to_datetime(np.ravel(sample), unit="s", utc=True).tz_convert(
                "Europe/Lisbon"
            )  # epoch seconds to datetime (Lisbon time)
            print(
                f"  corner (Europe/Lisbon): {dates.strftime('%Y-%m-%d %H:%M:%S').tolist()}"
            )
        else:
            print(f"  corner: {sample}")
    except Exception as e:
        print(f"  [ERROR] Failed to read corner for '{name}': {e}")


def main():
    with h5py.File(PATH, "r") as f:
        title("STRUCTURE")
        # Walk every dataset and print its metadata plus a small corner preview.
        f.visititems(show_information)

        # Load the cube axes and the sensor once; the axis checks reuse them.
        tp = f["Trace/POINTS_380:2264"]  # considering (axis 0, axis 1, axis 2)
        tt = f["Trace/Timestamps"][0, :]
        et = f["Electrical/Timestamps"][0, :]
        ee = f["Electrical/Electrical"][0, :]

        t_cold, t_warm = int(np.nanargmin(ee)), int(np.nanargmax(ee))
        title("COLD / WARM INSTANTS")
        print(
            f"cold: {pd.to_datetime(tt[t_cold], unit='s', utc=True).tz_convert('Europe/Lisbon').strftime('%Y-%m-%d %H:%M')}  {ee[t_cold]:.2f} units of temperature"
        )
        print(
            f"warm: {pd.to_datetime(tt[t_warm], unit='s', utc=True).tz_convert('Europe/Lisbon').strftime('%Y-%m-%d %H:%M')}  {ee[t_warm]:.2f} units of temperature"
        )
        print(
            f"delta T: {ee[t_warm] - ee[t_cold]:.2f} units of temperature | separation: {(tt[t_warm] - tt[t_cold]) / 3600:.1f} h"
        )

        title("AXIS 1 :: TIME")
        axis_time(tp, tt, et)

        title("AXIS 2 :: POSITION")
        is_valid = axis_position(tp, ee, tt)

        title("AXIS 0 :: FREQUENCY")
        axis_frequency(tp, ee, is_valid)


if __name__ == "__main__":
    main()
