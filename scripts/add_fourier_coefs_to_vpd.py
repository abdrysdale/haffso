#! /usr/bin/env python3

# Python imports
import os
import sys

# Module imports
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


if __name__ == "__main__":
    root_dir = "/data/VPD_bifurcation/"
    fit_dict = {
            "func" : haffso.basis.get_fourier_fit,
            "num_coefs" : 12,
            "maxfev" : int(1e9),
    }
    logger.debug(
        f"Adding {fit_dict['num_coefs']} Fourier coefficients to each patient in {root_dir}"
    )
    haffso.VPD.add_fit_coefs_to_vpd(root_dir, fit_dict=fit_dict)
    logger.info(f"Fourier coefficients added to {root_dir}")
