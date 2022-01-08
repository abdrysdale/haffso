#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os
import sys
import datetime
import re

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
import toml
from loguru import logger

def train_model(
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    criterion=nn.MSELoss(),
    lr=0.01,
    epochs=100000,
    hidden_size=36,
    hidden_layers=3,
    p=0.2,
    tol=1e-4,
    batch_size=64,
    shuffle=True,
    num_workers=6,
    vessels=None,
    vessel_x_pos=None,
    patients_in_RAM=10,
):
    """Trains the neural network model

    Args:
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        hidden_size (int, optional) : Number of neurons in each hidden layer. Defaults to 36.
        hidden_layers (int, optional) : Number of hidden layers. Defaults to 3.
        p (float, optional) : The dropout probability for each hidden layer.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.
        batch_size (int, optional) : Batch size passed into DataLoader.
            Defaults to 64.
        shuffle (bool, optional) : Whether to shuffle the dataset between epochs.
            Defaults to True.
        num_workers (int, optional) : Number of processes to generate batches in parallel.
            Defaults to 6.
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.
        patients_in_RAM (int, optional) : Number of patients to store in RAM
            Defaults to 10.
    Returns:
        model (torch nn model) : the final trained model.
    """

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
        patients_in_RAM=patients_in_RAM,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    # Initialises model
    in_features = dset[0][0].size
    out_features = 1
    logger.debug(
        "Initialising a regression model with {} input features.",
        in_features,
    )
    model = NeuralNetwork(
        in_features=in_features,
        out_features=out_features,
        hidden_size=hidden_size,
        hidden_layers=hidden_layers,
        p=p,
    ).to(device)
    logger.info("Model initialised:\n{}", model)

    # Initialises optimiser
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)

    # Sets up epoch output
    loss = 0
    running_loss = 0
    f = open("loss.log", "w")
    f.close()
    loss_log = open("loss.log", "a", buffering=1)

    print("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for epoch in t:
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            # Model computations
            optimiser.zero_grad()
            output = model(local_batch)
            loss = criterion(output, local_labels)
            loss.backward()
            optimiser.step()

            running_loss += np.abs(loss.item() / local_labels.mean().cpu())

        # Displays loss
        loss = running_loss / len(dataloader)
        t.set_description(f"Loss: {100 * loss:.4}%")
        t.refresh()
        running_loss = 0
        loss_log.write(f"{loss.numpy()}\n")
        if loss < tol and epoch:  # Breaks if within tolerance
            break

    loss_log.close()
    print(f"Finished training with loss: {loss}")

    return model, dset, epoch + 1


# Function for testing the model
def test_model(
    model,
    dset_train,
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    criterion=nn.MSELoss(),
    batch_size=64,
    shuffle=True,
    num_workers=6,
    vessels=None,
    vessel_x_pos=None,
):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        dset (torch custom dataset object) : A dataset object that was used to train the data.
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.

    Returns:
        test_score (float) : Test score for the test examples
    """
    logger.debug(f"Testing model...")

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        var_mean=dset_train.var_mean,
        var_stdev=dset_train.var_stdev,
        vessels=vessels,
        vessel_x_pos=vessel_x_pos,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    scores = []
    with torch.no_grad():
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            outputs = model(local_batch)
            loss = criterion(outputs, local_labels)
            score = np.abs(loss.item() / local_labels.mean().cpu())
            scores.append(score)

    final_score = np.mean(scores)

    logger.info(f"Model accuracy: {100 * final_score:.4f}%")
    return final_score


def save_model_stats(filename, stats):
    """Saves model statistics to a file.

    Args:
        filename (str) : Filename of the csv file to save the stats to
        stats (dict) : A dictionary of the statistics to save.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    new_file = not os.path.exists(filename)

    df = pd.DataFrame(stats, index=[0])
    df.to_csv(filename, mode="a", header=new_file, index=False)

    return True

def itrain_model(
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    **kwargs,
):
    """Trains the neural network model

    Args:
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        hidden_size (int, optional) : Number of neurons in each hidden layer. Defaults to 36.
        hidden_layers (int, optional) : Number of hidden layers. Defaults to 3.
        p (float, optional) : The dropout probability for each hidden layer.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.
        batch_size (int, optional) : Batch size passed into DataLoader.
            Defaults to 64.
        shuffle (bool, optional) : Whether to shuffle the dataset between epochs.
            Defaults to True.
        num_workers (int, optional) : Number of processes to generate batches in parallel.
            Defaults to 6.
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.
        patients_in_RAM (int, optional) : Number of patients to store in RAM
            Defaults to 10.
    Returns:
        model (torch nn model) : the final trained model.
    """

    # Sets default kwargs
    fields = kwargs.get("fields", None)
    channels = kwargs.get("channels", (1, 2, 4, 8, 16))
    kernel_size = kwargs.get("kernel_size", (1, 6))
    criterion = kwargs.get("criterion", nn.MSELoss())
    lr = kwargs.get("lr", 0.01)
    epochs = kwargs.get("epochs", 100000)
    tol = kwargs.get("tol", 1e-4)
    batch_size = kwargs.get("batch_size", 64)
    shuffle = kwargs.get("shuffle", True)
    num_workers = kwargs.get("num_workers", 6)

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        fields=fields,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    # Transfers the model to the device
    # Initialises the neural network
    model = NeuralNet(
        dset[0][0].shape[1:],
        no_outputs=1,
        chs=channels,
        kernel_size=kernel_size,
    ).to(device)

    # Initialises optimiser
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)

    # Sets up epoch output
    loss = 0
    running_loss = 0
    with open("loss.log", "w") as file:
        pass
    loss_log = open("loss.log", "a", buffering=1)

    print("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for epoch in t:
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            # Model computations
            optimiser.zero_grad()
            output = model(local_batch)
            loss = criterion(output, local_labels)
            loss.backward()
            optimiser.step()

            running_loss += np.abs(loss.item() / local_labels.mean().cpu())

        # Displays loss
        loss = running_loss / len(dataloader)
        t.set_description(f"Loss: {100 * loss:.4}%")
        t.refresh()
        running_loss = 0
        loss_log.write(f"{loss.numpy()}\n")
        if loss < tol and epoch:  # Breaks if within tolerance
            break

    loss_log.close()
    print(f"Finished training with loss: {loss}")

    return model, dset, epoch + 1


# Function for testing the model
def itest_model(
    model,
    dset_train,
    patient_dir_list,
    global_model_params_path,
    global_mesh_path,
    **kwargs,
):
    """Function for testing the model

    Args:
        model (torch nn model) : Trained torch nn model
        dset (torch custom dataset object) : A dataset object that was used to train the data.
        patient_dir_list (list) : A list of the patient directories in the dataset.
        global_model_params_path (str) : Path to the global model parameters file - used
            for mean normalisation and feature scaling.
        global_mesh_path (str) : Path to the global mesh file - used for mean normalisation
            and feature scaling.
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        vessels (list, optional) : A list of vessels indexes to include in the dataset.
            If None, then uses all vessels.
            Defaults to None.
        vessel_x_pos (float) : Only gets x at a specific point along each vessel.
            If None, then gets the entirety of the vessel.
            Defaults to None.

    Returns:
        test_score (float) : Test score for the test examples
    """
    logger.debug(f"Testing model...")

    # Gets the default arguments
    fields = kwargs.get("fields", None)
    criterion = kwargs.get("criterion", nn.MSELoss())
    batch_size = kwargs.get("batch_size", 64)
    shuffle = kwargs.get("shuffle", True)
    num_workers = kwargs.get("num_workers", 6)

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Loads in data
    dset = Dataset(
        patient_dir_list,
        global_model_params_path,
        global_mesh_path,
        var_mean=dset_train.var_mean,
        var_stdev=dset_train.var_stdev,
        fields=fields,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    scores = []
    with torch.no_grad():
        for i, (X, Y) in enumerate(dataloader):

            # Transfers to device (hopefully GPU)
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            outputs = model(local_batch)
            loss = criterion(outputs, local_labels)
            score = np.abs(loss.item() / local_labels.mean().cpu())
            scores.append(score)

    final_score = np.mean(scores)

    logger.info(f"Model accuracy: {100 * final_score:.4f}%")
    return final_score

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


def get_combinations(d):
    """Gets the combination of model parameters

    Args:
        d (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key".

    Returns:
        no_combinations (int) : Total number of combinations for the dictionary.
    """

    no_combinations = 1
    for key in d.keys():
        no_combinations *= len(d[key])

    combinations = np.empty((len(d.keys()), no_combinations), dtype=object)
    len_prev = 1
    for i, key in enumerate(d.keys()):

        repeated_key = np.empty((len(d[key]), len_prev), dtype=object)
        repeated_key[:, :] = np.array(d[key], ndmin=1)[:, None]
        repeated_key = repeated_key.flatten("C")
        len_prev = repeated_key.size

        no_repeats = int(no_combinations / len(repeated_key))
        combinations[i, :] = np.tile(repeated_key, no_repeats).flatten("F")

    return combinations


def batch_train(params, node=0, max_nodes=1, training_fn=run_training):
    """Performs batch training of neural network

    Args:

        params (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key" is a
            recognised keyword argument to the run_training() function and ["List", "of", "values"]
            are the values of the parameter "key".
        node (int, optional) : The current node to perform the training (used for parallelisation).
            Defaults to 0.
        max_nodes (int, optional) : The maximum number of nodes used in training (used for
            parallelisation).
            Defaults to 1.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    combinations = get_combinations(params)

    no_combinations = combinations.shape[1]
    no_indexes = int(no_combinations / max_nodes - node / max_nodes)
    indexes = np.arange(no_indexes) * max_nodes + node

    for idx in indexes:
        param_dict = {}
        for i, key in enumerate(params.keys()):
            param_dict[key] = combinations[i, idx]
        training_fn(**param_dict)

    return True
