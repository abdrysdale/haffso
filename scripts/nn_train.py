#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python imports
import os
import sys
import datetime
import re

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

    # File parameters
    model_name = "simple_adan56"
    model_save_dir = "data/models/"
    model_stats_file = os.path.join("data", "models", "stats.csv")
    data_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_100.hdf5"

    # Sets training parameters
    criterion = nn.MSELoss
    learning_rate = 1e-3
    epochs = 2000

    hidden_size = 490
    hidden_layers = 1
    dropout_prob = 0

    tolerance = 1e-4
    batch_size = 1024

    # Loads in data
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
        Y_train = da.from_array(f["scaled_data"][train_idx, -2][:, None], chunks=(batch_size, 1))

        # Sets training parameters
        model = train.train_model(
            X_train,
            Y_train,
            criterion=criterion(),
            lr=learning_rate,
            epochs=epochs,
            hidden_size=hidden_size,
            hidden_layers=hidden_layers, 
            p=dropout_prob, 
            tol=tolerance,
        )

        # Evaluates the model
        X_cv = da.from_array(f["scaled_data"][cv_idx, :-2], chunks=(batch_size, -1))
        Y_cv = da.from_array(f["scaled_data"][cv_idx, -2][:, None], chunks=(batch_size, 1))
        X_test = da.from_array(f["scaled_data"][test_idx, :-2], chunks=(batch_size, -1))
        Y_test = da.from_array(f["scaled_data"][test_idx, -2][:, None], chunks=(batch_size, 1))

        train_score = train.test_model(model, X_train, Y_train, criterion=criterion())
        cv_score = train.test_model(model, X_cv, Y_cv, criterion=criterion())
        test_score = train.test_model(model, X_test, Y_test, criterion=criterion())

        # Saves the model
        logger.debug("Saving model...")
        date = datetime.datetime.now()
        date = re.sub(" ", "_", f"{date}")
        date = re.sub(":", "-", f"{date}")
        model_path = os.path.join(model_save_dir, f"{date}_{model_name}.pth")
        torch.save(model, model_path)

        # Saves the stats
        stats = {
            "date" : date,
            "name" : model_name,
            "model_path" : model_path,
            "data_path" : data_path,
            "batch_size" : batch_size,
            "No features" : X_train.shape[1],
            "Train size" : X_train.shape[0],
            "CV size" : X_cv.shape[0],
            "Test size" : X_test.shape[0],
            "epochs" : epochs,
            "Loss" : criterion.__name__,
            "learning_rate" : learning_rate,
            "hidden_size" : hidden_size,
            "hidden_layers" : hidden_layers,
            "dropout_prob" : dropout_prob,
            "tolerance" : tolerance,
            "Train score" : train_score,
            "CV score" : cv_score,
            "Test score" : test_score,
        }
        train.save_model_stats(model_stats_file, stats)

if __name__ == "__main__":

    main()
