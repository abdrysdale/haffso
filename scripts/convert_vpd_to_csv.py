#! /usr/bin/env python
"""Converts VPD directories into a csv"""

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import VPD

def main():

    csv_path = "/mnt/veracrypt1/VPD_ADAN56/ADAN56.csv"
    dir_path = "/mnt/veracrypt1/VPD_ADAN56/"
    VPD.gen_csv_from_dirs(csv_path, dir_path)

    return True

if __name__ == "__main__":

    main()
