#! /usr/bin/env python
"""Scripts to perform parameter tuning""" 

# Python imports
import os
import sys

# Module imports
import click
from loguru import logger
import numpy as np
from torch import nn

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import param_tune

def run_training(**kwargs):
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

    # File parameters
    model_name = kwargs.get("model_name", "simple_adan56")
    model_save_dir = kwargs.get("model_save_dir", "data/models/")
    model_stats_file = kwargs.get(
        "model_stats_file", os.path.join("data", "models", "stats.csv")
    )
    data_path = kwargs.get("data_path", "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/")
    toml_file = kwargs.get(
        "toml_file", "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_model_params.toml"
    )
    mesh_file = kwargs.get(
        "mesh_file", "/mnt/veracrypt1/VPD_ADAN56_SIMPLE/global_mesh.xls"
    )

    # Dataset parameters
    no_patients = kwargs.get("no_patients", 100)
    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)

    # Sets training parameters
    criterion = kwargs.get("criterion", nn.MSELoss)
    learning_rate = kwargs.get("learning_rate", 1e-3)
    epochs = kwargs.get("epochs", 1000)

    hidden_size = kwargs.get("hidden_size", None)
    hidden_layers = kwargs.get("hidden_layers", 1)
    dropout_prob = kwargs.get("dropout_prob", 0)

    tolerance = kwargs.get("tolerance", 1e-4)
    batch_size = kwargs.get("batch_size", 1024)
    num_workers = kwargs.get("num_workers", 7)
    shuffle = kwargs.get("shuffle", True)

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
    )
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
    )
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
    )

    # Saves the model
    logger.debug("Saving model...")
    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")
    model_path = os.path.join(model_save_dir, f"{date}_{model_name}.pth")
    torch.save(model, model_path)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{date}_{model_name}.hdf5")
    dset_train.to_hdf5(data_path)

    # Loads cv and test datasets to get sizes
    dset_cv = train.Dataset(
        patient_cv_dirs,
        toml_file,
        mesh_file,
    )
    dset_test = train.Dataset(
        patient_test_dirs,
        toml_file,
        mesh_file,
    )

    # Saves the stats
    stats = {
        "date": date,
        "name": model_name,
        "model_path": model_path,
        "data_path": f"{data_path} ({no_patients})",
        "batch_size": batch_size,
        "No features": dset_train[0][0].size,
        "Train size": len(dset_train),
        "CV size": len(dset_cv),
        "Test size": len(dset_test),
        "epochs": epochs,
        "Loss": criterion.__name__,
        "learning_rate": learning_rate,
        "hidden_size": hidden_size,
        "hidden_layers": hidden_layers,
        "dropout_prob": dropout_prob,
        "tolerance": tolerance,
        "Train score": train_score,
        "CV score": cv_score,
        "Test score": test_score,
    }
    train.save_model_stats(model_stats_file, stats)

    return True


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

    params = {
        "data_path" : ["/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"],
        "model_stats_file" : ["data/models/full_network_stats.csv"],
        "model_name" : ["simple_adan56_full_network"],
        "no_patients" : [10],
        "epochs" : [1],
        "hidden_size" : [None],
        "hidden_layers" : [2],
        "learning_rate" : [1e-3],
        "batch_size" : [1024],
    }

    param_tune.batch_train(params, node=ntask, max_nodes=max_task)


if __name__ == "__main__":

    main()
