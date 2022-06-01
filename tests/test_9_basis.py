#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from loguru import logger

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

    tol = 1e-3

    num_coefs = 1
    params = [1, 1, 2, 2]
    t = np.linspace(0, 1, 200)
    fs_true = basis.fourier(
        params,
        t,
    )

    fit_params = basis.get_fourier_fit(fs_true, t, num_coefs=num_coefs)
    assert np.all(np.abs(fit_params - params) / params < tol)
    logger.info(
        f"Maximum error on fit: {np.max(np.abs(fit_params - params)/params)*100:.3f}%"
    )
    logger.info(
        f"Mean error on fit: {np.mean(np.abs(fit_params - params)/params)*100:.3f}%"
    )


if __name__ == "__main__":
    print("Testing basis functions...")
    test_fourier()
    test_get_fourier_fit()
    print("Basis functions passed.")
