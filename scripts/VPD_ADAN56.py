""" Builds a virtual patient database for the ADAN56 network. """

#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import VPD

if __name__ == "__main__":

    # Sets log level
    logger.remove()
    logger.add(
        sys.stderr,
        level="ERROR",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # Generates VPD
    VPD.generate_vpd(
            no_patients=2,
            VPD_dir="data/VPD_ADAN56/",
            patient_dirs=False,
            global_model_params_file="data/VPD_ADAN56/global_model_params.toml",
            global_mesh_file="data/VPD_ADAN56/global_mesh.xls",
    )
