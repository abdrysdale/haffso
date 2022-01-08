#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os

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
