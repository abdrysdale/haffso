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


def test_fourier():

    # Tests numpy
    args = (1, 2, 3, 4)
    t_axis_np = np.linspace(0, 1, 100)

    fs_np = basis.fourier(args, t_axis_np)
    fs_np_true = args[0] * np.cos(2 * np.pi * args[1] * t_axis_np) + args[2] * np.sin(
        2 * np.pi * args[3] * t_axis_np
    )

    assert isinstance(fs_np, np.ndarray)
    assert np.all(fs_np == fs_np_true)

    # Tests torch
    args = (1, 2, 3, 4)
    t_axis_torch = torch.linspace(0, 1, 10)

    fs_torch = basis.fourier(args, t_axis_torch)
    fs_torch_true = args[0] * torch.cos(2 * torch.pi * args[1] * t_axis_torch) + args[
        2
    ] * torch.sin(2 * torch.pi * args[3] * t_axis_torch)

    assert isinstance(fs_torch, torch.Tensor)
    assert torch.all(fs_torch == fs_torch_true)


def test_get_fourier_fit():

    # Tests a sample sine wave
    tol = 1e-2

    params = [1, 1, 2, 2]
    num_coefs = int(len(params) / 4)
    t = np.linspace(0, 1, 200)
    fs_true = basis.fourier(params, t)

    fit_params = basis.get_fourier_fit(fs_true, t, num_coefs=num_coefs)
    error = np.abs(fit_params - params) / params
    logger.info(
        f"Maximum error on ideal fit: {np.max(np.abs(fit_params - params)/params)*100:.3f}%"
    )
    logger.info(
        f"Mean error on ideal fit: {np.mean(np.abs(fit_params - params)/params)*100:.3f}%"
    )
    assert np.all(error < tol)

    # Tests on a pressure wave
    tol = 6e-2
    soln_file = "tests/test_data/patient_0001/solution.hdf5"
    with h5py.File(soln_file, "r") as file:
        pres_wave = file["P"][:]
        t = file["t"][:]
        final_vessel_pos = file["global_elems"][:][-1, -1]

    num_coefs = 3
    for i in range(final_vessel_pos):
        wave = pres_wave[i, :]
        fit_params = basis.get_fourier_fit(wave, t, num_coefs=num_coefs)
        param_wave = basis.fourier(fit_params, t)

        error = np.abs(param_wave - wave)
        error[wave != 0] /= wave[wave != 0]
        assert np.all(error < tol)
    logger.info(
        f"Fit real pressure waves with {num_coefs*4} total coefficients with < {100*tol}% error."
    )


if __name__ == "__main__":
    print("Testing basis functions...")
    test_fourier()
    test_get_fourier_fit()
    print("Basis functions passed.")
