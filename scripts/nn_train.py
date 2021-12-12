#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python imports
import os
import sys
import datetime
import re
import multiprocessing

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

    # File parameters
    model_name = "simple_bifurcation"
    model_save_dir = "/app/data/models/"
    model_stats_file = f"/app/data/models/stats_{model_name}.csv"
    data_path = "/data/VPD_bifurcation/"
    toml_file = "/data/VPD_bifurcation/global_model_params.toml"
    mesh_file = "/data/VPD_bifurcation/global_mesh.xls"

    # Sets network parameters
    vessels = None
    vessel_x_pos = None
    no_patients = 100

    # Sets training parameters
    criterion = nn.MSELoss
    learning_rate = 1e-3
    epochs = 1000

    hidden_size = None
    hidden_layers = 3
    dropout_prob = 0

    tolerance = 0
    batch_size = 2010
    shuffle = True
    num_workers = multiprocessing.cpu_count()
    patients_in_RAM = no_patients

    # Gets a list of patient directories
    patient_dir_list = np.array(train.get_patient_dir_list(data_path, no_patients))
    train_idx, cv_idx, test_idx = train.split_data(len(patient_dir_list))
    patient_train_dirs = patient_dir_list[train_idx]

    # Sets training parameters
    model, dset_train, epochs = train.train_model(
        patient_train_dirs,
        toml_file,
        mesh_file,
        criterion=criterion(),
        lr=learning_rate,
        epochs=epochs,
        hidden_size=hidden_size,
        hidden_layers=hidden_layers, 
        p=dropout_prob, 
        tol=tolerance,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
        patients_in_RAM=patients_in_RAM,
    )

    # Evaluates the model
    patient_cv_dirs = patient_dir_list[cv_idx]
    patient_test_dirs = patient_dir_list[test_idx]
    train_score = train.test_model(
        model, 
        dset_train, 
        patient_train_dirs, 
        toml_file, 
        mesh_file,
        criterion=criterion(),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
    )
    if np.any(cv_idx):
        cv_score = train.test_model(
            model, 
            dset_train, 
            patient_cv_dirs, 
            toml_file, 
            mesh_file,
            criterion=criterion(),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            vessels=vessels,
            vessel_x_pos=vessel_x_pos,
        )
    else:
        cv_score = None

    if np.any(test_idx):
        test_score = train.test_model(
            model, 
            dset_train, 
            patient_train_dirs, 
            toml_file, 
            mesh_file,
            criterion=criterion(),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            vessels=vessels,
            vessel_x_pos=vessel_x_pos,
        )
    else:
        test_score = None


    # Saves the model
    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")
    model_path = os.path.join(model_save_dir, f"{date}_{model_name}.pth")
    logger.debug(f"Saving model to {model_path}")
    torch.save(model, model_path)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{date}_{model_name}.hdf5")
    dset_train.to_hdf5(data_path)

    # Loads cv and test datasets to get sizes
    dset_cv = train.Dataset(
        patient_cv_dirs,
        toml_file,
        mesh_file,
        patients_in_RAM=patients_in_RAM,
    )
    dset_test = train.Dataset(
        patient_test_dirs,
        toml_file,
        mesh_file,
        patients_in_RAM=patients_in_RAM,
    )

    # Prints directory split
    logger.debug(
            f"Training patients:{patient_train_dirs}\n"
            f"CV patients:{patient_cv_dirs}\n"
            f"Test patients:{patient_test_dirs}\n"
    )

    # Saves the stats
    stats = {
        "date" : date,
        "name" : model_name,
        "model_path" : model_path,
        "data_path" : f"{data_path} ({no_patients})",
        "batch_size" : batch_size,
        "No features" : dset_train[0][0].size,
        "Train size" : len(dset_train),
        "CV size" : len(dset_cv),
        "Test size" : len(dset_test),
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

