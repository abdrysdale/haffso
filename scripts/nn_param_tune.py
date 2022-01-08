#! /usr/bin/env python
"""Scripts to perform parameter tuning"""

# Python imports
import os
import sys

# Module imports
import click
from loguru import logger
import numpy as np
import torch

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import train
from src.neural_net import dataset
from src.neural_net import evaluate
from src.neural_net import network

def train_fn(**kwargs):
    """Runs the main training and saving script

    Keyword Args:
        model_name (str) : Name of the model.
            Defaults to "simple_adan56".
        model_save_dir (str) : Directory to save the trained model.
            Defaults to "data/models/".
        model_stats_files (str) : CSV file path to save the model statistics.
            Defaults to "data/models/stats.csv".
        data_path (str) : Path to the directory of patient data.
            Defaults to "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/".
        toml_file (str) : Path to the global model parameters toml file.
            Defaults to "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_model_params.toml".
        mesh_file (str) : Path to the global mesh file.
            Defaults to "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_mesh.xls".
        no_patients (int) : Number of patients to include in the dataset - total of training,
            cross validation and test sets.
            Defaults to 10.
        split_frac (list) : The split fractions for the training, cross validation and test sets
            respectively.
            Defaults to [0.8, 0.1, 0.1].
        seed (int) : Seed for the random split of the patients.
            Defaults to 42.
        criterion (torch.nn loss criterion) : Loss criterion for the training.
            Defaults to torch.nn.MSELoss.
        learning_rate (float) : Learning rate for back propagation.
            Defaults to 1e-3.
        epochs (int) : Number of epochs.
            Defaults to 1000.
        hidden_size (int) : Size of every hidden layer. If None, the first hidden layer is the same
            size as the input layer and each subsequent hidden layer linearly decreases to the
            size of the output layer.
            Defaults to None.
        hidden_layers (int) : Number of hidden layers.
            Defaults to 1.
        dropout_prob (float) : Dropout probability ranging between 0 (no dropout) and 1 (drops all
            nodes) which is applied to each layer.
            Defaults to 0.
        tolerance (float) : If the loss is below a certain tolerance, then the learning will stop
            early.
            Defaults to 1e-4.
        batch_size (int) : The size of the batches passed to the dataloader.
            Defaults to 1024.
        num_workers (int) : Number of workers to load data.
            Defaults to 7.
        shuffle (bool) : If True, shuffles the data between epochs, else leaves in the same order.
    """
    # pylint: disable=too-many-locals

    # File parameters
    model_name = kwargs.get("model_name", "simple_adan56")
    model_save_dir = kwargs.get("model_save_dir", "data/models/")
    model_stats_file = kwargs.get(
        "model_stats_file", os.path.join("data", "models", "stats.csv")
    )
    data_path = kwargs.get("data_path", "/data/VPD_ADAN56_SIMPLE/")
    toml_file = kwargs.get(
        "toml_file", "/data/VPD_ADAN56_SIMPLE/global_model_params.toml"
    )
    mesh_file = kwargs.get("mesh_file", "/data/VPD_ADAN56_SIMPLE/global_mesh.xls")
    loss_file = kwargs.get("loss_file", "loss.log")

    # Dataset parameters
    no_patients = kwargs.get("no_patients", 100)
    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)

    # Sets training parameters
    criterion = kwargs.get("criterion", torch.nn.MSELoss)
    learning_rate = kwargs.get("learning_rate", 1e-3)
    epochs = kwargs.get("epochs", 1000)
    optim = kwargs.get("optim", torch.optim.AdamW)

    hidden_size = kwargs.get("hidden_size", None)
    hidden_layers = kwargs.get("hidden_layers", 1)
    dropout_prob = kwargs.get("dropout_prob", 0)

    tolerance = kwargs.get("tolerance", 1e-4)
    batch_size = kwargs.get("batch_size", 1024)
    num_workers = kwargs.get("num_workers", 7)
    shuffle = kwargs.get("shuffle", True)

    patients_in_RAM = kwargs.get("patients_in_RAM", 10) # pylint: disable=invalid-name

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

    return True


@click.command()
@click.option("-n", "--ntask", default=0, help="Current task number")
@click.option("-m", "--max_task", default=1, help="Max number of tasks.")
def main(ntask, max_task):
    """Main task for running parameter tuning."""

    # Sets log level
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    params = {
        "data_path" : ["/data/VPD_ADAN56_SIMPLE/"],
        "model_stats_file" : ["/app/data/models/full_network_stats.csv"],
        "model_name" : ["simple_adan56_full_network"],
        "no_patients" : [10],
        "epochs" : [1],
        "hidden_size" : [None],
        "hidden_layers" : [2],
        "learning_rate" : [1e-3],
        "batch_size" : [1024],
    }

    train.batch_train(params, train_fn, node=ntask, max_nodes=max_task)


if __name__ == "__main__":

    main() # pylint: disable=no-value-for-parameter
