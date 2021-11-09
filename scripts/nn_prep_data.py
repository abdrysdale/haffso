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
        array, headers = prep_data.scale_norm_array(array, headers=headers, rm_cols=True)
        logger.info("Data has been feature scaled and mean normalised!")

        # Saves the result
        logger.debug(f"Saving the result to {file_path}.")
        loc = "scaled_data"
        if loc in f: del f[loc]
        array.to_hdf5(file_path, "scaled_data")
        loc = 'scaled_headers'
        if loc in f: del f[loc]
        f.create_dataset(loc, data=headers) 
        print("Done!")

if __name__ == "__main__":
    main()
