#! /usr/bin/env python
"""Converts VPD directories into a single hdf5 file"""

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import VPD

def main():

    hdf5_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_1000.hdf5"
    dir_path = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"
    VPD.gen_hdf5_from_dirs(
            hdf5_path, 
            dir_path, 
            no_patients=100,
            single_cardiac_cycle=True, 
            vessel=76,
    )

    return True

if __name__ == "__main__":

    main()
