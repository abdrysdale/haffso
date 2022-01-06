# Python Imports
import os
import sys
import inspect

# Module imports
import numpy as np
import torch
import tqdm
import matplotlib.pyplot as plt

# Local imports
BASE_PATH = os.path.dirname(os.getcwd())
sys.path.append(BASE_PATH)
from src.neural_net import itrain
from src.neural_net import train

def main():

    # Dataset parameters
    data_path = "/data/VPD_bifurcation_E/"
    toml_file = "/data/VPD_bifurcation_E/global_model_params.toml"
    mesh_file = "/data/VPD_bifurcation_E/global_mesh.xls"
    fields = "youngs_mod"
    no_patients = 1000
    split_frac = [0.8, 0.1, 0.1]
    seed = 42

    # Model parameters
    channels = (1, 2, 4, 8, 16)
    kernel_size = (1, 6)

    # Training parameters
    criterion = nn.MSELoss()
    lr = 1e-2
    epochs = 10000
    tol = 1e-4

    # Data loader parameters
    batch_size = 1
    shuffle = True
    num_workers = 6

    # Gets the training, cv and test datasets
    patient_dir_list = np.array(train.get_patient_dir_list(data_path, no_patients))
    split_idx = train.split_data(no_patients, split_frac=split_frac, seed=seed)

    itrain.train_model(
        patient_dir_list,
        toml_file,
        mesh_file,
        fields=fields,
        channels=channels,
        kernel_size=kernel_size,
        criterion=criterion,
        lr=lr,
        epochs=epochs,
        tol=tol,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
