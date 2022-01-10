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
import matplotlib

matplotlib.use("TKAgg")

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

def main(): # pylint: disable=too-many-locals
    """ Main evaluate function."""

    # File Parameters
    data_path = "/data/VPD_ADAN56_SIMPLE/"
    model_path = "data/models/2021-11-19_17-23-23.324991_simple_adan56_full_network.pth"
    sep = "."
    model_dataset_path = sep.join(model_path.split(sep)[:-1]) + ".hdf5"

    # Patient parameters
    patient_no = 11
    vessel_pos = 100

    # Loads in dataset
    logger.debug("Loading in data...")
    patient_dir = np.array(haffso.nn.dataset.get_patient_dir_list(data_path, patient_no))[[-1]]

    dset = haffso.nn.dataset.pointwise_from_hdf5(
        model_dataset_path,
        patient_dir_list=patient_dir,
    )

    vessel_t = np.arange(dset.t[0].size) * dset.x[0].size + vessel_pos
    X = np.zeros((vessel_t.size, dset[0][0].size)) # pylint: disable=invalid-name
    y = np.zeros((vessel_t.size)) # pylint: disable=invalid-name
    for i in range(vessel_t.size):
        X[i, :], y[i] = dset[vessel_t[i]]
    X, y = torch.tensor(X).float(), torch.tensor(y).float() # pylint: disable=invalid-name

    # Gets scaling function
    scale_fn = haffso.nn.evaluate.scale_function(dset.var_mean, dset.var_stdev)

    # Loads model
    model = torch.load(model_path)

    # Compares plots
    haffso.nn.evaluate.compare_plot(
        model,
        X,
        y,
        t=dset.t[0],
        display=True,
        ylabel="Pressure (kPa)",
        scale_fn=scale_fn,
    )

    # Gets attribution scores
    attributions = haffso.nn.evaluate.explain_model(model, X)
    top_attr, top_headers = haffso.nn.evaluate.top_total_attributions(attributions, dset.headers, N=30)
    haffso.nn.evaluate.plot_total_attributions(top_attr, top_headers)

if __name__ == "__main__":
    main()
