#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from loguru import logger
import h5py

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import basis


def test_get_fourier_fit():

    # Tests on a pressure wave
    soln_file = "tests/test_data/patient_0001/solution.hdf5"
    with h5py.File(soln_file, "r") as file:
        pres_wave = file["P"][:]
        t = file["t"][:]
        final_vessel_pos = file["global_elems"][:][-1, -1]

    tol_and_num_coef = ((1e-2, 100), (5e-2, 30))
    for (tol, num_coefs) in tol_and_num_coef:
        for i in range(final_vessel_pos):
            wave = pres_wave[i, :]
            fit_params = basis.get_fourier_fit(wave, max_coefs=num_coefs)
            param_wave = basis.fourier(fit_params, t)

            error = np.abs(param_wave - wave)
            error[wave != 0] /= wave[wave != 0]
            assert np.all(error < tol)
        logger.info(
            f"Fit real pressure waves with {num_coefs} total coefficients with < {100*tol}% error."
        )


if __name__ == "__main__":
    print("Testing basis functions...")
    test_get_fourier_fit()
    print("Basis functions passed.")
