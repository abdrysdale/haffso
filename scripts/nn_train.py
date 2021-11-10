#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python imports
import os
import sys

# Module imports
import numpy as np
import dask.array as da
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

    # Sets training parameters
    criterion = nn.MSELoss()
    learning_rate = 1e-3
    epochs = 1000

    hidden_size = 64
    hidden_layers = 9
    dropout_prob = 0

    tolerance = 1e-4
    batch_size = 1024

    # Loads in data
    data_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_100.hdf5"
    with h5py.File(data_path, mode="r") as f:
        no_samples = f["scaled_data"].shape[0]
        headers = np.array(f["headers"])

        # Splits data
        split_frac = [0.8, 0.1, 0.1]
        train_idx, cv_idx, test_idx = train.split_data(
                no_samples,
                split_frac=split_frac, 
                seed=42
        )
        logger.debug("Loading in data...")
        X_train = da.from_array(f["scaled_data"][train_idx, :-2], chunks=(batch_size, -1))
        Y_train = da.from_array(f["scaled_data"][train_idx, -2], chunks=batch_size)

        # Sets training parameters
        model = train.train_model(
            X_train,
            Y_train,
            criterion=criterion,
            lr=learning_rate,
            epochs=epochs,
            hidden_size=hidden_size,
            hidden_layers=hidden_layers, 
            p=dropout_prob, 
            tol=tolerance,
        )

        # Evaluates the model
        X_cv = da.from_array(f["scaled_data"][cv_idx, :-2], chunks=(batch_size, -1))
        Y_cv = da.from_array(f["scaled_data"][cv_idx, -2], chunks=batch_size)
        X_test = da.from_array(f["scaled_data"][test_idx, :-2], chunks=(batch_size, -1))
        Y_test = da.from_array(f["scaled_data"][test_idx, -2], chunks=batch_size)
        train_score = train.test_model(model, X_train, Y_train)
        cv_score = train.test_model(model, X_cv, Y_cv)
        test_score = train.test_model(model, X_test, Y_test)

        # Saves the model
        logger.debug("Saving model...")
        model_path = "data/models/adan_simple.pth"
        torch.save(model, model_path)

if __name__ == "__main__":

    main()
