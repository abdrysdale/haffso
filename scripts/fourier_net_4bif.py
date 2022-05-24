"""A script for training the Fourier Neural Network"""
#! /usr/bin/env python3

# Python Imports
import os
import sys

# Module imports
import numpy as np
import torch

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
    model_name = kwargs.get("model_name", "naive_fourier_4vessel_bif")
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
    mesh_cols = kwargs.get("mesh_cols", None)
    param_fields = kwargs.get("param_fields", None)

    # Sets training parameters
    criterion = kwargs.get("criterion", torch.nn.MSELoss)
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
    )
    dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
    )

    # Adds to the database
    table_dict = {
        "rowid":  "INTEGER UNIQUE",
        "model_path" : "TEXT",
        "dataset_path" : "TEXT",
        "no_patients" : "INTEGER",
        "batch_size" : "INTEGER",
        "no_features" : "INTEGER",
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

    # Saves the stats
    stats = {
        "no_patients": no_patients,
        "batch_size": batch_size,
        "no_features": dset.get_input_size(),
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

if __name__ == "__main__":
    train_fn(model_name="fourier_test", epochs=10, no_patients=10)
