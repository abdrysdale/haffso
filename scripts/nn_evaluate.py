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
    data_path = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"
    toml_file = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_model_params.toml"
    mesh_file = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_mesh.xls"
    model_path = "data/models/2021-11-12_14-02-29.462211_simple_adan56.pth"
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
        top_attr, top_headers = evaluate.top_total_attributions(attributions, headers, N=30)
        evaluate.plot_total_attributions(top_attr, top_headers)

if __name__ == "__main__":
    main()
