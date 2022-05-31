#! /usr/bin/env python3

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def main(idx=0, max_idx=1):
    root_dir = "/data/VPD_bifurcation/"
    tol = 1e-12
    fit_dict = {
        "func" : haffso.basis.get_fourier_fit,
        "num_coefs" : 12,
        "maxfev" : int(1e9),
        "ftol" : 0,
        "xtol" : tol,
        "gtol" : 0,
    }
    logger.debug(
        f"Adding {fit_dict['num_coefs']} Fourier coefficients to each patient in {root_dir}"
    )
    haffso.VPD.add_fit_coefs_to_vpd(root_dir, fit_dict=fit_dict, idx=idx, max_idx=max_idx)
    logger.info(f"Fourier coefficients added to {root_dir}")

if __name__ == "__main__":
    main()
