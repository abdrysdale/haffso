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
import click

# Local imports
BASE_PATH = os.path.dirname(os.getcwd())
sys.path.append(BASE_PATH)
from src.neural_net import itrain
from src.neural_net import train
from src.neural_net import param_tune
from src import log

@log.debug
def itraining_fn(**kwargs):

    # Model saving parameters
    model_name = kwargs.get("model_name", "simple_bifurcation_E")
    model_save_dir = kwargs.get("model_save_dir", "/app/data/models/")
    model_stats_file = kwargs.get("model_stats_file", f"/app/data/models/stats_{model_name}.csv")

    # Dataset parameters
    data_path = kwargs.get("data_path", "/data/VPD_bifurcation_E/")
    toml_file = kwargs.get("toml_file", "/data/VPD_bifurcation_E/global_model_params.toml")
    mesh_file = kwargs.get("mesh_file", "/data/VPD_bifurcation_E/global_mesh.xls")
    fields = kwargs.get("fields", "youngs_mod")
    no_patients = kwargs.get("no_patients", 10)
    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)

    # Model parameters
    channels = kwargs.get("channels", [1, 2, 4, 8, 16])
    channel_scale = kwargs.get("channel_scale", 1) # Used so channels can be scaled with a single number
    kernel_size = kwargs.get("kernel_size", [1, 6])
    kernel_1d = kwargs.get("kernel_1d", 0) # Used to set a 1D kernel with a single number

    # Scales channels and kernel (if needed)
    channels[1:] = [ chn * channel_scale for chn in channels[1:] ]
    kernel_size[1] = kernel_1d if kernel_1d else kernel_size[1]

    # Training parameters
    epochs = kwargs.get("epochs", 10)
    criterion = kwargs.get("criterion", torch.nn.MSELoss)
    lr = kwargs.get("lr", 1e-2)
    tol = kwargs.get("tol", 1e-4)

    # Data loader parameters
    batch_size = kwargs.get("batch_size", 1)
    shuffle = kwargs.get("shuffle", True)
    num_workers = kwargs.get("num_workers", 1)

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
        "channel_scale" : channel_scale,
	"kernel_1d" : kernel_1d,
        "Train score" : scores[0],
        "CV score" : scores[1],
        "Test score" : scores[2],
    }
    train.save_model_stats(model_stats_file, stats)

@click.command()
@click.option("-n", "--ntask", default=0, help="Current task number")
@click.option("-m", "--max_task", default=1, help="Max number of tasks.")
def main(ntask, max_task):

    # Sets log level
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # Defines the tuning parameters
    params = {
        "epochs" : [10000],
        "no_patients" : [1000],
        "lr" : [1e-6],
        "batch_size" : [1],
        "channel_scale" : [1, 2, 3, 4, 5],
        "kernel_1d" : [2, 3, 4, 5, 6],
    }

    param_tune.batch_train(
       params, node=ntask, max_nodes=max_task, training_fn=itraining_fn
    ) 

if __name__ == "__main__":
    main()
