"""A script for training the Fourier Neural Network"""
#! /usr/bin/env python3

# Python Imports
import os
import sys
import shutil
import time

# Module imports
import numpy as np
import torch
from loguru import logger
import click

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

def train_fn(**kwargs):
    """Runs the main training and saving script

    Keyword Args:
        model_name (str) : Name of the model.
            Defaults to "naive_fourier_4vessel_bif".
        model_save_dir (str) : Directory to save the trained model.
            Defaults to "data/models/".
        model_stats_files (str) : CSV file path to save the model statistics.
            Defaults to "data/models/stats.csv".
        data_path (str) : Path to the directory of patient data.
            Defaults to "/data/VPD_ADAN56_SIMPLE/".
        toml_file (str) : Path to the global model parameters toml file.
            Defaults to "/data/VPD_ADAN56_SIMPLE/global_model_params.toml".
        mesh_file (str) : Path to the global mesh file.
            Defaults to "/data/VPD_ADAN56_SIMPLE/global_mesh.xls".
        no_patients (int) : Number of patients to include in the dataset - total of training,
            cross validation and test sets.
            Defaults to 10.
        split_frac (list) : The split fractions for the training, cross validation and test sets
            respectively.
            Defaults to [0.8, 0.1, 0.1].
        seed (int) : Seed for the random split of the patients.
            Defaults to 42.
        mesh_cols (list) : A list of column names for the mesh to include in training.
            If None, will use all columns.
            Defaults to None.
        param_fields (list) : A list of parameter fields for the model parameters to include in
            training. If None, will use all fields.
            Defaults to None.
        criterion (torch.nn loss criterion) : Loss criterion for the training.
            Defaults to torch.nn.MSELoss.
        learning_rate (float) : Learning rate for back propagation.
            Defaults to 1e-3.
        epochs (int) : Number of epochs.
            Defaults to 1000.
        layers (int) : Size of each layer.
            If the size of the input layer is not the same as the input data will prepend a layer.
            Defaults to [10, 4].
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
    model_name = kwargs.get("model_name", "scaled_coef_fourier_4vessel_bif_test")
    model_save_dir = kwargs.get("model_save_dir", f"/app/data/models/{model_name}")
    db_path = kwargs.get("db_path", f"/app/data/models/{model_name}.sqlite3")
    data_path = kwargs.get("data_path", "/data/VPD_bifurcation/")
    toml_file = kwargs.get(
        "toml_file", "/data/VPD_bifurcation/global_model_params.toml"
    )
    mesh_file = kwargs.get("mesh_file", "/data/VPD_bifurcation/global_mesh.xls")

    # Dataset parameters
    no_patients = kwargs.get("no_patients", 100)
    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)
    mesh_cols = kwargs.get("mesh_cols", ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"])
    param_fields = kwargs.get("param_fields", ["youngs_mod", "fs_a", "fs_b", "fs_w", "bpm", "vessel_length_scale", "pres_sys"])

    # Sets training parameters
    criterion = kwargs.get("criterion", haffso.nn.loss.WMSELoss)
    learning_rate = kwargs.get("learning_rate", 1e-3)
    epochs = kwargs.get("epochs", 1000)
    optim = kwargs.get("optim", torch.optim.AdamW)

    layers = kwargs.get("layers", [10, 4])
    dropout_prob = kwargs.get("dropout_prob", 0)

    tolerance = kwargs.get("tolerance", 0)
    batch_size = kwargs.get("batch_size", 1024)
    num_workers = kwargs.get("num_workers", 7)
    shuffle = kwargs.get("shuffle", True)

    patients_in_RAM = kwargs.get("patients_in_RAM", no_patients) # pylint: disable=invalid-name

    # Makes the model_save_dir if needed
    os.makedirs(model_save_dir, exist_ok=True)

    # Gets a list of patient directories
    patient_dir_list = np.array(haffso.nn.dataset.get_patient_dir_list(data_path, no_patients))
    split_indexes = haffso.nn.dataset.split_data(
            len(patient_dir_list),
            split_frac=split_frac,
            seed=seed,
    )

    dset = haffso.nn.dataset.FourierPressureData(
            patient_dir_list[split_indexes[0]],
            mesh_cols=mesh_cols,
            fields=param_fields,
            patients_in_RAM=patients_in_RAM,
            num_coefs=layers[-1],
    )
    dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
    )

    # Gets target standardisation variables
    batch_mids = torch.zeros(layers[-1])
    batch_ranges = torch.zeros(layers[-1])
    num_batches = 1
    for _, target in dataloader:
        batch_mids += torch.mean(target, dim=0)
        batch_ranges += torch.std(target, dim=0)
        num_batches += 1
    batch_mids /= num_batches
    batch_ranges /= num_batches
    batch_ranges[batch_ranges == 0] = 1

    # Reloads data with standardisation variables
    dset = haffso.nn.dataset.FourierPressureData(
            patient_dir_list[split_indexes[0]],
            mesh_cols=mesh_cols,
            fields=param_fields,
            patients_in_RAM=patients_in_RAM,
            num_coefs=layers[-1],
            target_mids=batch_mids,
            target_ranges=batch_ranges,
    )
    dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
    )

    # Formats the model layers
    if layers[0] != dset.get_input_size():
        layers.insert(0, dset.get_input_size())

    # Gets the input upper and lower bounds
    indexes = np.cumsum(dset.num_elems_per_patient) - 1
    data = np.zeros((len(indexes), len(dset[0][0][0])))
    for i, index in enumerate(indexes):
        data[i, :] = dset[index][0][0]
    mid = [*np.mean(data, axis=0)] # Data
    mid.append(dset.vessel_boundaries[0].shape[0] / 2) # Vessel indexes
    mid.append(0.5) # Vessel axial position
    ranges = [*np.std(data, axis=0)] # Data
    ranges.append(dset.vessel_boundaries[0].shape[0]) # Vessel indexes
    ranges.append(1) # Vessel axial position

    # Adds to the database
    table_dict = {
        "rowid":  "INTEGER UNIQUE",
        "model_path" : "TEXT",
        "dataset_path" : "TEXT",
        "no_patients" : "INTEGER",
        "batch_size" : "INTEGER",
        "no_features" : "INTEGER",
        "mid" : "TEXT",
        "range" : "TEXT",
        "output_mid" : "TEXT",
        "output_range" : "TEXT",
        "train_size" : "INTEGER",
        "cv_size" : "INTEGER",
        "test_size" : "INTEGER",
        "epochs" : "INTEGER",
        "criterion" : "TEXT",
        "optim": "TEXT",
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

    # Checks if the model is already in the database
    stats = {
        "no_patients": no_patients,
        "batch_size": batch_size,
        "no_features": dset.get_input_size(),
        "mid" : mid,
        "range" : ranges,
        "output_mid" : [b.item() for b in batch_mids],
        "output_range" : [b.item() for b in batch_ranges],
        "train_size": len(split_indexes[0]),
        "cv_size": len(split_indexes[1]),
        "test_size": len(split_indexes[2]),
        "epochs": epochs,
        "criterion": criterion.__name__,
        "optim": optim.__name__,
        "learning_rate": learning_rate,
        "layers": layers,
        "dropout_prob": dropout_prob,
        "tolerance": tolerance,
        "train_score": 1e9,
        "cv_score": 1e9,
        "test_score": 1e9,
    }
    query_fields = [
        "no_patients",
        "batch_size",
        "no_features",
        "train_size",
        "criterion",
        "learning_rate",
        "layers",
        "dropout_prob",
    ]
    model, stats = haffso.nn.load.model_from_database(
            stats_db,
            stats,
            query_fields,
            sort_by="epochs",
            model_class=haffso.nn.network.FourierNet,
    )
    save_key = haffso.nn.train.get_key(model_name)
    running_loss_path = os.path.join(model_save_dir, f"{save_key}_running_loss.csv")

    train_epochs = epochs - stats["epochs"]
    if train_epochs < 1:
        logger.warning(
            "This model has already been trained for more epochs "
            "or this is a new model.\n"
            "Skipping model loading."
        )
        train_epochs = epochs
    else:
        logger.info(f"Loading model from checkpoint:\n{stats}")
        shutil.copy(stats["running_loss"], running_loss_path)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{save_key}.hdf5")
    dset.to_hdf5(data_path)

    # Saves the arrays
    train_patients_path = os.path.join(model_save_dir, f"{save_key}_train_patients.npy")
    np.save(train_patients_path, patient_dir_list[split_indexes[0]])

    cv_patients_path = os.path.join(model_save_dir, f"{save_key}_cv_patients.npy")
    np.save(cv_patients_path, patient_dir_list[split_indexes[1]])

    test_patients_path = os.path.join(model_save_dir, f"{save_key}_test_patients.npy")
    np.save(test_patients_path, patient_dir_list[split_indexes[2]])

    stats.pop("rowid", None)
    stats["model_path"] = "Not saved"
    stats["running_loss"] = running_loss_path
    stats["dataset_path"] = f"{data_path}"
    stats["running_loss"] = running_loss_path
    stats["train_patients"] = train_patients_path
    stats["cv_patients"] = cv_patients_path
    stats["test_patients"] = test_patients_path
    stats["layers"] = f"{layers}"
    rowid = stats_db.add(stats)

    # Sets training parameters
    loss_weights = torch.ones(layers[-1])
    loss_weights[0] = torch.sum(loss_weights[1:])
    model, return_epochs = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=criterion(loss_weights, density=True),
        learning_rate=learning_rate,
        epochs=train_epochs,
        tol=tolerance,
        optim=optim,
        loss_path=running_loss_path,
    )
    if epochs > train_epochs:
        return_epochs += stats["epochs"]

    # Evaluates the model
    scores = np.zeros(len(split_indexes))
    for i, indexes in enumerate(split_indexes):
        dset_temp = haffso.nn.dataset.FourierPressureData(
                patient_dir_list[indexes],
                mesh_cols=mesh_cols,
                fields=param_fields,
                patients_in_RAM=patients_in_RAM,
                num_coefs=layers[-1],
                target_mids=batch_mids,
                target_ranges=batch_ranges,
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
            criterion=criterion(loss_weights, density=True),
        )

    # Saves the model
    model_path = os.path.join(model_save_dir, f"{save_key}.pth")
    torch.save(model.state_dict(), model_path)

    # Updates database with model entries
    trained_stats = {
        "model_path": f"{model_path}",
        "epochs" : return_epochs,
        "train_score": scores[0],
        "cv_score": scores[1],
        "test_score": scores[2],
    }

    stats_db.update(rowid, trained_stats)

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

    layer_list = [
        [50, 12],
        #[50, 31, 12],
        #[50, 36, 24, 12],
        #[50, 40, 30, 20, 12],
        #[50, 50, 12],
        #[50, 50, 50, 12],
        #[50, 50, 50, 50, 12],
    ]


    # Adds a pause to allow for the first instance to create the database
    if ntask != 0:
        time.sleep(60)

    params = {
        "no_patients" : [10],
        "epochs" : [50000],
        "learning_rate" : [1e-3],
        "dropout_prob" : [0],
        "num_workers" : [7],
        "layers" : layer_list,
    }

    haffso.nn.train.batch_train(params, train_fn, node=ntask, max_nodes=max_task)


if __name__ == "__main__":

    main() # pylint: disable=no-value-for-parameter
