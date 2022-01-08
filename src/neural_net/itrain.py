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



class Block(nn.Module):
    """Class for individual blocks that contain perform relu(conv2(relu(conv1(x))))"""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        """
        Args:
            in_ch (int) : Number of input channels.
            out_ch (int) : Output number of channels
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x):
        return self.relu(self.conv2(self.relu(self.conv1(x))))


class Encoder(nn.Module):
    def __init__(self, chs=(3, 64, 128, 256, 512, 1024), kernel_size=3):
        """Encoder module

        Args:
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
        """
        super().__init__()
        self.enc_blocks = nn.ModuleList(
            [Block(chs[i], chs[i + 1], kernel_size) for i in range(len(chs) - 1)]
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        ftrs = []
        for block in self.enc_blocks:
            x = block(x)
            ftrs.append(x)
            x = self.pool(x)
        return ftrs


class NeuralNet(nn.Module):
    def __init__(
        self, in_dims, no_outputs=1, chs=(3, 64, 128, 256, 512, 1024), kernel_size=3
    ):
        """Neural Network that includes encoder plus a fully connected layer

        Args:
            in_dims (list) : The input dimensions of the data passed to the NeuralNet.
            no_outputs (int, optional) : The number of outputs.
                Defaults to 1.
            chs (tuple, optional) : List of channels sizes in encoder.
                Defaults to (3, 64, 128, 265, 512, 1024).
            kernel_size (int, optional) : Size of the kernel.
                Defaults to 3.
        """
        super().__init__()
        self.encoder = Encoder(chs=chs, kernel_size=kernel_size)
        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()

        # Gets the size of the final encoded input
        in_features = np.prod(
            self.encoder(torch.randn(1, 1, in_dims[0], in_dims[1]))[-1].shape
        )
        self.linear = nn.Linear(in_features, no_outputs)

    def forward(self, x):
        x = self.encoder(x)[-1]
        x = self.linear(self.flatten(self.relu(x)))
        return x


def train_model(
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
def test_model(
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
