#! /usr/bin/env python
"""Converts VPD directories into a single hdf5 file"""

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

def main():

    no_patients=1000
    hdf5_path = f"/mnt/veracrypt1/VPD_HDF5_files/ADAN56_{no_patients}.hdf5"
    dir_path = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"
    haffso.VPD.gen_hdf5_from_dirs(
            hdf5_path, 
            dir_path, 
            no_patients=no_patients,
            single_cardiac_cycle=True, 
            vessel=76,
    )

    return True

if __name__ == "__main__":

    main()
