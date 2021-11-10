#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import h5py
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import train

def main():

    # Loads in data
    logger.debug("Loading in data...")
    data_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_100.hdf5"
    with h5py.File(data_path, mode="r") as f:
        data = np.array(f["scaled_data"])
        headers = np.array(f["headers"])
    data = torch.from_numpy(data)

    # Splits data
    split_frac = [0.8, 0.1, 0.1]
    X, Y = train.split_data(data[:, :-2], data[:, -2], split_frac=split_frac, seed=42)
    X_train, X_cv, X_test = X
    Y_train, Y_cv, Y_test = Y

    # Sets training parameters
    model = train.train_model(
        X_train,
        Y_train[:, None],
        criterion=nn.MSELoss(),
        lr=1e-3,
        epochs=10000,
        hidden_size=32,
        hidden_layers=4,
        p=0,
        tol=1e-4,
    )

    # Evaluates the model
    train_score = train.test_model(model, X_train, Y_train[:, None])
    cv_score = train.test_model(model, X_cv, Y_cv[:, None])
    test_score = train.test_model(model, X_test, Y_test[:, None])

    # Saves the model
    logger.debug("Saving model...")
    model_path = "data/models/adan_simple.pth"
    torch.save(model, model_path)

if __name__ == "__main__":

    main()
