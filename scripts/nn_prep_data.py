#! /usr/bin/env python """ Prepares the data for machine learning application."""
# Python imports
import os
import sys

# Module imports
import numpy as np
import h5py
import dask.array as da
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import prep_data

def main():
   
    # Loads in file
    file_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_1000.hdf5"
    with h5py.File(file_path, "a") as f:
        array = da.from_array(f["data"], chunks=(None, 1))
        headers = np.asarray(f["headers"])
        logger.debug(f"Loaded in array of shape {array.shape} with chunks {array.chunks}")

        # Prepares data
        logger.debug("Beginning mean normalisation and feature scaling...")
        rtn_dict = prep_data.scale_norm_array(array, headers=None, rm_cols=False)
        logger.info("Data has been feature scaled and mean normalised!")

        # Saves the result
        logger.debug(f"Saving the result to {file_path}.")
        for key in list(rtn_dict.keys()):
            if key in f: del f[key]
            if not isinstance(rtn_dict[key], da.core.Array):
                f.create_dataset(key, data=rtn_dict[key]) 
            else:
                rtn_dict[key].to_hdf5(file_path, key)
        print("Done!")

if __name__ == "__main__":
    main()
