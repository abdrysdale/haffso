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

    hidden_size = 32
    hidden_layers = 3
    dropout_prob = 0

    tolerance = 1e-4
    batch_size = 64
    shuffle = True
    num_workers = 6

    # Loads in data
    logger.debug("Loading in data...")
    data_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_1000.hdf5"
    with h5py.File(data_path, mode="r") as f:
        data = da.from_array(f["scaled_data"], chunks=(batch_size, None))
        headers = np.array(f["headers"])

        # Splits data
        split_frac = [0.8, 0.1, 0.1]
        train_idx, cv_idx, test_idx = train.split_data(
                data.shape[0], 
                split_frac=split_frac, 
                seed=42
        )
        X = data[:, :-2]
        Y = data[:, -2]

        # Sets training parameters
        model = train.train_model(
            X,
            Y,
            indexes=train_idx,
            criterion=criterion,
            lr=learning_rate,
            epochs=epochs,
            hidden_size=hidden_size,
            hidden_layers=hidden_layers, 
            p=dropout_prob, 
            tol=tolerance,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

        # Evaluates the model
        train_score = train.test_model(
            model, 
            X, 
            Y,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )
        cv_score = train.test_model(
            model, 
            X, 
            Y,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )
        test_score = train.test_model(
            model, 
            X, 
            Y,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

        # Saves the model
        logger.debug("Saving model...")
        model_path = "data/models/adan_simple.pth"
        torch.save(model, model_path)

if __name__ == "__main__":

    main()
