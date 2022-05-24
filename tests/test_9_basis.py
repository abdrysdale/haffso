#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import basis


def test_fourier():

    # Tests numpy
    args = (1, 2, 3, 4)
    t_axis_np = np.linspace(0, 1, 10)

    fs_np = basis.fourier(args, t_axis_np)
    fs_np_true = (
        args[1] / 2
        + args[2] * np.cos(args[0] * t_axis_np)
        + args[3] * np.sin(args[0] * t_axis_np)
    )

    assert isinstance(fs_np, np.ndarray)
    assert np.all(fs_np == fs_np_true)

    # Tests torch
    args = (1, 2, 3, 4)
    t_axis_torch = torch.linspace(0, 1, 10)

    fs_torch = basis.fourier(args, t_axis_torch)
    fs_torch_true = (
        args[1] / 2
        + args[2] * torch.cos(args[0] * t_axis_torch)
        + args[3] * torch.sin(args[0] * t_axis_torch)
    )

    assert isinstance(fs_torch, torch.Tensor)
    assert torch.all(fs_torch == fs_torch_true)


if __name__ == "__main__":
    print("Testing basis functions...")
    test_fourier()
    print("Basis functions passed.")
