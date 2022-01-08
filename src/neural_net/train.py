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


class NeuralNetwork(nn.Module):
    """Defines the neural network class

    Attributes:
        in_features (int) : Number of input features.
        out_features (int, optional) : Number of output features.
        hidden_size (int, optional) : Number of nodes per hidden layer.
            If None, linearly decreases hidden layer size from in_features to out_features.
            Defaults to 512.
        hidden_layers (int, optional) : Number of hidden layers.
            Defaults to 5.
        p (float, optional) : Drop out probability applied to each hidden layer.
            Expected values are between 0 (no drop out) and 1 (drops every node).
            Defaults to 0.
    """

    def __init__(
        self, in_features, out_features=1, hidden_size=512, hidden_layers=5, p=0
    ):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()

        if hidden_size:
            # Initial layer
            layers = [nn.Linear(in_features, hidden_size), nn.ReLU()]

            # Hidden layers
            for i in range(hidden_layers):
                layers.append(nn.Linear(hidden_size, hidden_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=p))

            # Output layer
            layers.append(nn.Linear(hidden_size, out_features))
        else:
            # Initial layer
            layers = [nn.Linear(in_features, in_features), nn.ReLU()]

            layer_diff = int((in_features - out_features) / hidden_layers)
            prev_layer_size = in_features
            for i in range(hidden_layers):
                layer_size = in_features - i * layer_diff
                layers.append(nn.Linear(prev_layer_size, layer_size))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=p))
                prev_layer_size = layer_size

            # Output layer
            layers.append(nn.Linear(layer_size, out_features))

        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


def get_patient_dir_list(path_to_dirs, no_patients):
    """Gets a list of patient directories.

    Args:
        path_to_dirs (str) : Path to the directory containing all the patient directories.
        no_patients (int) : Number of patient directories to get.

    Returns:
        dir_list (list) : A list of patient directories.
    """
    dirs = sorted(next(os.walk(path_to_dirs))[1])[:no_patients]
    dir_list = [os.path.join(path_to_dirs, _dir) for _dir in dirs]
    return dir_list


def split_data(total_length, split_frac=None, seed=0):
    """Splits the data (and headers) according to the split fraction

    Args:
        total_length (int) : The total number of indexes for the complete dataset.
        split_frac (ndarray, optional) : A numpy array of the split fractions in the order:
            [training, cross validation, test].
            If None, defaults to [0.8, 0.1, 0.1].
            Defaults to None.
        seed (int) : A seed for the torch random split.
            Defaults to 0.

    Returns
        train_idx (ndarray) : An ndarray of the train indexes.
        cv_idx (ndarray) : An ndarray of the cv indexes.
        test_idx (ndarray) : An ndarray of the test indexes.
    """

    if not np.any(split_frac):
        split_frac = np.array([0.8, 0.1, 0.1])
    else:
        split_frac = np.array(split_frac)

    # Initialises random seed
    torch.manual_seed(seed)

    # Gets the split sizes
    split_sizes = (split_frac * total_length).astype(np.int32)
    split_sizes[2] = total_length - split_sizes[0] - split_sizes[1]

    # Splits the indexes
    rand_perm = torch.randperm(total_length).numpy()
    train_idx = rand_perm[: split_sizes[0]]
    cv_idx = rand_perm[split_sizes[0] : split_sizes[0] + split_sizes[1]]
    test_idx = rand_perm[split_sizes[0] + split_sizes[1] :]

    logger.debug(
        f"Samples in training set {split_sizes[0]}\n"
        f"Samples in cv set {split_sizes[1]}\n"
        f"Samples in test set {split_sizes[2]}\n"
    )

    return np.sort(train_idx), np.sort(cv_idx), np.sort(test_idx)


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
