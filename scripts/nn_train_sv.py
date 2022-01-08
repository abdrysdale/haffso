#! /usr/bin/env python
"""Trains a neural network to replace the physics solver for a single vessel"""

# Python imports
import os
import sys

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
from src.neural_net import dataset
from src.neural_net import network
from src.neural_net import train
from src.neural_net import evaluate

def main(): # pylint: disable=too-many-locals
    """Main function to train a single vessel"""

    # File parameters
    model_name = "simple_adan56_sv"
    model_save_dir = "data/models/"
    model_stats_file = os.path.join("data", "models", "stats_sv.csv")
    data_path = "/data/VPD_ADAN56_SIMPLE/"
    toml_file = "/data/VPD_ADAN56_SIMPLE/global_model_params.toml"
    mesh_file = "/data/VPD_ADAN56_SIMPLE/global_mesh.xls"
    loss_file = "loss.log"

    # Sets network parameters
    vessels = [57]
    vessel_x_pos = 0.5  # Midpoint of vessel
    no_patients = 100

    # Data parameters
    split_frac = [0.8, 0.1, 0.1]
    seed = 42

    # Sets training parameters
    criterion = nn.MSELoss
    optim = torch.optim.AdamW
    learning_rate = 1e-3
    epochs = 10000

    hidden_size = None
    hidden_layers = 3
    dropout_prob = 0

    tolerance = 0
    batch_size = 2010
    shuffle = True
    num_workers = 7
    patients_in_RAM = 100 # pylint: disable=invalid-name

    # Gets a list of patient directories
    patient_dir_list = np.array(dataset.get_patient_dir_list(data_path, no_patients))
    split_indexes = dataset.split_data(
            len(patient_dir_list),
            split_frac=split_frac,
            seed=seed,
    )

    # Sets up data loader
    dset = dataset.Pointwise_Dataset(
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
    model = network.FFNN(
            dset[0][0].shape[0],
            out_features=1,
            hidden_size=hidden_size,
            hidden_layers=hidden_layers,
            p=dropout_prob,
    )

    # Sets training parameters
    model, epochs = train.train_model(
        model,
        dataloader,
        criterion=criterion(),
        learning_rate=learning_rate,
        epochs=epochs,
        tol=tolerance,
        loss_file=loss_file,
        optim=optim,
    )

    # Evaluates the model
    scores = np.zeros(len(split_indexes))
    for i, indexes in enumerate(split_indexes):
        dset_temp = dataset.Pointwise_Dataset(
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

        scores[i] = evaluate.test_model(
            model,
            dataloader_temp,
            criterion=criterion(),
        )

    # Saves the model
    save_key = train.save_model(model, model_name, model_save_dir)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{save_key}.hdf5")
    dset.to_hdf5(data_path)

    # Saves the stats
    stats = {
        "model_filename": save_key,
        "model_save_dir" : model_save_dir,
        "data_path": f"{data_path} ({no_patients})",
        "batch_size": batch_size,
        "No features": dset[0][0].size,
        "Train size": len(split_indexes[0]),
        "CV size": len(split_indexes[1]),
        "Test size": len(split_indexes[2]),
        "epochs": epochs,
        "Loss": criterion.__name__,
        "learning_rate": learning_rate,
        "hidden_size": hidden_size,
        "hidden_layers": hidden_layers,
        "dropout_prob": dropout_prob,
        "tolerance": tolerance,
        "Train score": scores[0],
        "CV score": scores[1],
        "Test score": scores[2],
    }
    train.save_model_stats(model_stats_file, stats)

    # Prints directory split
    logger.debug(
            f"Training patients:{patient_dir_list[split_indexes[0]]}\n"
            f"CV patients:{patient_dir_list[split_indexes[1]]}\n"
            f"Test patients:{patient_dir_list[split_indexes[2]]}\n"
    )

if __name__ == "__main__":

    main()
