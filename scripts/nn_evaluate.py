#! /usr/bin/env python
"""Evaluates a neural network comparing with original model"""

# Python imports
import os
import sys

# Module imports
import numpy as np
import dask.array as da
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

    # Parameters
    data_path = "/mnt/veracrypt1/VPD_HDF5_files/ADAN56_100.hdf5"
    model_path = "data/models/2021-11-11_21-15-50.756296_simple_adan56.pth"
    patient_index = -0.5

    # Loads data
    logger.debug("Loading in data...")
    with h5py.File(data_path, mode="r") as f:
        data = da.from_array(f["scaled_data"])
        headers = np.array(f["headers"])
        means = np.array(f["means"])
        ranges = np.array(f["ranges"])

        # Gets data for a specific patient
        patient_loc = data[:, 1] == patient_index
        X = torch.from_numpy(data[patient_loc, :-2].compute()).float()
        y = data[patient_loc, -2][:, None].compute()

        # Gets scaling function
        scale_fn = evaluate.scale_function(means[-2], ranges[-2])

        # Loads model
        model = torch.load(model_path)

        # Compares plots
        evaluate.compare_plot(
            model, 
            X, 
            y, 
            display=True, 
            ylabel=headers[-2], 
            scale_fn=scale_fn,
        )

        # Gets attribution scores
        attributions = evaluate.explain_model(model, X)

        ttl_attributions = np.sum(attributions, axis=0)
        sort_indexes = np.argsort(ttl_attributions)
        top_attr = ttl_attributions[sort_indexes[:50]]
        top_headers = headers[sort_indexes[:50]]

        evaluate.plot_total_attributions(top_attr, top_headers)

if __name__ == "__main__":
    main()
