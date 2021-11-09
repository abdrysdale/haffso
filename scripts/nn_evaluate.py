#! /usr/bin/env python
"""Evaluates a neural network comparing with original model"""

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from torch import nn
import h5py
from tqdm import tqdm
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import evaluate

def main():

    # Loads in inputs

    # Gets neural network results
    file_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_1000.hdf5"
    with h5py.File(file_path, "r") as f:
        headers = np.asarray(f["headers"])
        means = np.asarray(f["means"])
        ranges = np.asarray(f["ranges"])

    x = evaluate.scale_norm_inputs(input_vec, means, ranges)
    model = torch.load("data/models/adan_simple.pth")

    # Gets physical simulation results

    # Compares


