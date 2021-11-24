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
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("TKAgg")

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import evaluate
from src.neural_net import train

def main():

    # File Parameters
    data_path = "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"
    model_path = "data/models/2021-11-19_17-23-23.324991_simple_adan56_full_network.pth"
    sep = "."
    model_dataset_path = sep.join(model_path.split(sep)[:-1]) + ".hdf5"

    # Patient parameters
    patient_no = 11
    vessel_pos = 100

    # Loads in dataset
    logger.debug("Loading in data...")
    patient_dir = np.array(train.get_patient_dir_list(data_path, patient_no))[[-1]]

    dset = train.Dataset( # This step is redundant and only used to create a dataset object
        patient_dir,
        "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_model_params.toml",
        "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_mesh.xls",
    )
    dset.from_hdf5(model_dataset_path, patient_dir)

    vessel_t = np.arange(dset.t[0].size) * dset.x[0].size + vessel_pos
    X = np.zeros((vessel_t.size, dset[0][0].size))
    y = np.zeros((vessel_t.size))
    for i in range(vessel_t.size):
        X[i, :], y[i] = dset[vessel_t[i]]
    X, y = torch.tensor(X).float(), torch.tensor(y).float()

    # Gets scaling function
    scale_fn = evaluate.scale_function(dset.var_mean, dset.var_stdev)

    # Loads model
    model = torch.load(model_path)

    # Compares plots
    evaluate.compare_plot(
        model, 
        X, 
        y, 
        t=dset.t[0],
        display=True, 
        ylabel="Pressure (kPa)",
        scale_fn=scale_fn,
    )

    # Gets attribution scores
    attributions = evaluate.explain_model(model, X)
    top_attr, top_headers = evaluate.top_total_attributions(attributions, dset.headers, N=30)
    evaluate.plot_total_attributions(top_attr, top_headers)

if __name__ == "__main__":
    main()
