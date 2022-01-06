# Python Imports
import os
import sys
import inspect
import datetime
import re

# Module imports
import numpy as np
import torch
import tqdm
import matplotlib.pyplot as plt
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.getcwd())
sys.path.append(BASE_PATH)
from src.neural_net import itrain
from src.neural_net import train

def main():

    # Model saving parameters
    model_name = "simple_bifurcation_E"
    model_save_dir = "/app/data/models/"
    model_stats_file = f"/app/data/models/stats_{model_name}.csv"

    # Dataset parameters
    data_path = "/data/VPD_bifurcation_E/"
    toml_file = "/data/VPD_bifurcation_E/global_model_params.toml"
    mesh_file = "/data/VPD_bifurcation_E/global_mesh.xls"
    fields = "youngs_mod"
    no_patients = 10
    split_frac = [0.8, 0.1, 0.1]
    seed = 42

    # Model parameters
    channels = (1, 2, 4, 8, 16)
    kernel_size = (1, 6)

    # Training parameters
    epochs = 10
    criterion = torch.nn.MSELoss
    lr = 1e-2
    tol = 1e-4

    # Data loader parameters
    batch_size = 1
    shuffle = True
    num_workers = 6

    # Gets the training, cv and test datasets
    patient_dir_list = np.array(train.get_patient_dir_list(data_path, no_patients))
    split_idx = train.split_data(no_patients, split_frac=split_frac, seed=seed)

    model, dset_train, epochs = itrain.train_model(
        patient_dir_list[split_idx[0]],
        toml_file,
        mesh_file,
        fields=fields,
        channels=channels,
        kernel_size=kernel_size,
        criterion=criterion(),
        lr=lr,
        epochs=epochs,
        tol=tol,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    scores = np.zeros(len(split_idx))
    for i, dir_indexes in enumerate(split_idx):
        scores[i] = itrain.test_model(
                model,
                dset_train,
                patient_dir_list[dir_indexes],
                toml_file,
                mesh_file,
                fields=fields,
                criterion=criterion(),
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
        )

    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")
    model_path = os.path.join(model_save_dir, f"{date}_{model_name}.pth")
    logger.debug(f"Saving model to {model_path}")
    torch.save(model, model_path)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{date}_{model_name}.hdf5")
    dset_train.to_hdf5(data_path)

    stats = {
        "date" : date,
        "name" : model_name,
        "model_path" : model_path,
        "data_path" : f"{data_path} ({no_patients})",
        "batch_size" : batch_size,
        "No features" : dset_train[0][0].size,
        "Train size" : len(split_idx[0]),
        "CV size" : len(split_idx[1]),
        "Test size" : len(split_idx[2]),
        "epochs" : epochs,
        "Loss" : criterion.__name__,
        "learning_rate" : lr,
        "tolerance" : tol,
        "Train score" : scores[0],
        "CV score" : scores[1],
        "Test score" : scores[2],
    }
    train.save_model_stats(model_stats_file, stats)

if __name__ == "__main__":
    main()
