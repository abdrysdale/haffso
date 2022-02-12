#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python imports
import os
import sys
import multiprocessing
import json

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
import haffso

def main(): # pylint: disable=too-many-locals
    """Main training function"""

    # File parameters
    model_name = "simple_bifurcation_test"
    model_save_dir = f"/app/data/models/{model_name}/"
    db_path = f"/app/data/models/{model_name}.sqlite3"
    data_path = "/data/VPD_bifurcation/"
    toml_file = "/data/VPD_bifurcation/global_model_params.toml"
    mesh_file = "/data/VPD_bifurcation/global_mesh.xls"

    # Makes the model_save_dir if needed
    os.makedirs(model_save_dir, exist_ok=True)

    # Sets network parameters
    vessels = None
    vessel_x_pos = None
    no_patients = 10

    # Data parameters
    split_frac = [0.8, 0.1, 0.1]
    seed = 42
    batch_size = 201
    shuffle = True
    num_workers = multiprocessing.cpu_count()
    patients_in_RAM = no_patients # pylint: disable=invalid-name

    # Sets training parameters
    criterion = nn.MSELoss
    optim = torch.optim.AdamW
    learning_rate = 1e-3
    epochs = 1

    hidden_size = None
    hidden_layers = 3
    dropout_prob = 0
    tolerance = 0

    # Gets a list of patient directories
    patient_dir_list = np.array(haffso.nn.dataset.get_patient_dir_list(data_path, no_patients))
    split_indexes = haffso.nn.dataset.split_data(
            len(patient_dir_list),
            split_frac=split_frac,
            seed=seed,
    )

    # Sets up data loader
    dset = haffso.nn.dataset.Pointwise_Dataset(
            patient_dir_list[split_indexes[0]],
            toml_file,
            mesh_file,
            patients_in_RAM=patients_in_RAM,
            vessels=vessels,
            vessel_x_pos=vessel_x_pos,
    )
    dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
    )

    # Sets up the model
    model = haffso.nn.network.FFNN(
            dset[0][0].shape[0],
            out_features=1,
            hidden_size=hidden_size,
            hidden_layers=hidden_layers,
            p=dropout_prob,
    )

    # Sets training parameters
    model, epochs, running_loss = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=criterion(),
        learning_rate=learning_rate,
        epochs=epochs,
        tol=tolerance,
        optim=optim,
    )

    # Evaluates the model
    scores = np.zeros(len(split_indexes))
    for i, indexes in enumerate(split_indexes):
        dset_temp = haffso.nn.dataset.Pointwise_Dataset(
                patient_dir_list[indexes],
                toml_file,
                mesh_file,
                patients_in_RAM=patients_in_RAM,
        )
        dataloader_temp = torch.utils.data.DataLoader(
                dset_temp,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
        )

        scores[i] = haffso.nn.evaluate.test_model(
            model,
            dataloader_temp,
            criterion=criterion(),
        )

    table_dict = {
        "rowid":  "INTEGER UNIQUE",
        "model_path" : "TEXT",
        "dataset_path" : "TEXT",
        "no_patients" : "INTEGER",
        "batch_size" : "INTEGER",
        "no_features" : "TEXT",
        "train_size" : "INTEGER",
        "cv_size" : "INTEGER",
        "test_size" : "INTEGER",
        "epochs" : "INTEGER",
        "criterion" : "TEXT",
        "learning_rate" : "REAL",
        "layers" : "TEXT",
        "dropout_prob" : "REAL",
        "tolerance" : "REAL",
        "train_score" : "REAL",
        "cv_score" : "REAL",
        "test_score" : "REAL",
        "running_loss" : "TEXT",
        "train_patients": "TEXT",
        "cv_patients": "TEXT",
        "test_patients": "TEXT",
    }
    stats_db = haffso.nn.evaluate.StatsDB(db_path, table_name=model_name, table_dict=table_dict)

    # Saves the model
    model_path = haffso.nn.train.save_model(model, model_name, model_save_dir)
    save_key = model_path.split('/')[-1].split(".")[0]

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{save_key}.hdf5")
    dset.to_hdf5(data_path)

    # Saves the arrays
    running_loss_path = os.path.join(model_save_dir, f"{save_key}_running_loss.npy")
    np.save(running_loss_path, running_loss)

    train_patients_path = os.path.join(model_save_dir, f"{save_key}_train_patients.npy")
    np.save(train_patients_path, patient_dir_list[split_indexes[0]])

    cv_patients_path = os.path.join(model_save_dir, f"{save_key}_cv_patients.npy")
    np.save(cv_patients_path, patient_dir_list[split_indexes[1]])

    test_patients_path = os.path.join(model_save_dir, f"{save_key}_test_patients.npy")
    np.save(test_patients_path, patient_dir_list[split_indexes[2]])

    # Saves the stats
    stats = {
        "model_path": model_path,
        "dataset_path": f"{data_path}",
        "no_patients": no_patients,
        "batch_size": batch_size,
        "no_features": dset[0][0].size,
        "train_size": len(split_indexes[0]),
        "cv_size": len(split_indexes[1]),
        "test_size": len(split_indexes[2]),
        "epochs": epochs,
        "criterion": criterion.__name__,
        "learning_rate": learning_rate,
        "layers": f"{[hidden_size for _ in range(hidden_layers)]}",
        "dropout_prob": dropout_prob,
        "tolerance": tolerance,
        "train_score": scores[0],
        "cv_score": scores[1],
        "test_score": scores[2],
        "running_loss": running_loss_path,
        "train_patients": train_patients_path,
        "cv_patients": cv_patients_path,
        "test_patients": test_patients_path,
    }
    stats_db.add(stats)


if __name__ == "__main__":

    main()
