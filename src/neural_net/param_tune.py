#! /usr/bin/env python
"""Scripts to perform parameter tuning""" 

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
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from src.neural_net import train

def run_training(**kwargs):
    """Runs the main training and saving script

    TODO:
        * Add kwargs description
    """

    # File parameters
    model_name = kwargs.get("model_name", "simple_adan56")
    model_save_dir = kwargs.get("model_save_dir", "data/models/")
    model_stats_file = kwargs.get("model_stats_file", os.path.join("data", "models", "stats.csv"))
    data_path = kwargs.get("data_path", "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_100.hdf5")

    # Sets training parameters
    criterion = kwargs.get("criterion", nn.MSELoss)
    learning_rate = kwargs.get("learning_rate", 1e-3)
    epochs = kwargs.get("epochs", 2000)

    hidden_size = kwargs.get("hidden_size", 490)
    hidden_layers = kwargs.get("hidden_layers", 1)
    dropout_prob = kwargs.get("dropout_prob", 0)

    tolerance = kwargs.get("tolerance", 1e-4)
    batch_size = kwargs.get("batch_size", 1024)

    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)

    # Loads in data
    with h5py.File(data_path, mode="r") as f:
        no_samples = f["scaled_data"].shape[0]
        headers = np.array(f["headers"])

        # Splits data
        train_idx, cv_idx, test_idx = train.split_data(
                no_samples,
                split_frac=split_frac, 
                seed=seed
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

def get_combinations(d):
    """ Gets the combination of model parameters

    Args:
        d (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key".

    Returns:
        no_combinations (int) : Total number of combinations for the dictionary.
    """

    no_combinations = 1
    for key in d.keys():
        no_combinations *= len(d[key])

    combinations = np.zeros((len(d.keys()), no_combinations))
    len_prev = 1
    for i, key in enumerate(d.keys()):

        repeated_key = np.zeros((len(d[key]), len_prev))
        repeated_key += np.array(d[key])[:, None]
        repeated_key = repeated_key.flatten("C")
        len_prev = repeated_key.size

        no_repeats = int(no_combinations / len(repeated_key))
        combinations[i, :] = np.tile(repeated_key, no_repeats).flatten("F")

    return combinations


def batch_train(params, node=0, max_nodes=1):
    """ Performs batch training of neural network

    Args:

        params (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key" is a
            recognised keyword argument to the run_training() function and ["List", "of", "values"]
            are the values of the parameter "key".
        node (int, optional) : The current node to perform the training (used for parallelisation).
            Defaults to 0. 
        max_nodes (int, optional) : The maximum number of nodes used in training (used for 
            parallelisation).
            Defaults to 1. 

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    combinations = get_combinations(params)

    no_combinations = combinations.shape[1]
    no_indexes = int(no_combinations / max_nodes - node/max_nodes)
    indexes = np.arange(no_indexes) * max_nodes + node

    for idx in indexes:
        for i, key in enumerate(d.keys()):
            print(f"{key} : {combinations[i, idx]}")
        print("---")

    assert np.unique(combinations, axis=1).shape[1] == combinations.shape[1]

if __name__ == "__main__":

    d = {
        "epochs" : [100, 1000, 2000],
        "h_size" : [490, 220],
        "h_layers" : [8, 4, 2],
    }

    batch_train(d)
