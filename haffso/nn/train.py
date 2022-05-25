#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os
import datetime
import re
import random

# Module imports
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from torch import nn
import tqdm
import h5py
from loguru import logger


def train_model(
    model,
    dataloader,
    **kwargs,
):
    """Trains the neural network model

    Args:
        criterion (torch loss object, optional) : The loss criterion.
            Defaults to torch.nn.CrossEntropyLoss()
        lr (float, optional) : The learning rate. Defaults to 0.01
        epochs (int, optional) : The number of epochs to train the model.
            Defaults to 100,000.
        tol (float, optional) : Tolerance for minimum loss function. Defaults to 1e-4.

    Returns:
        model (torch nn model) : the final trained model.
    """

    # Sets default kwargs
    criterion = kwargs.get("criterion", nn.MSELoss())
    learning_rate = kwargs.get("learning_rate", 0.01)
    epochs = kwargs.get("epochs", 100000)
    tol = kwargs.get("tol", 1e-4)
    optim = kwargs.get("optim", torch.optim.AdamW)
    loss_path = kwargs.get("loss_path", "loss.csv")

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Transfers the model to the device
    model = model.to(device)

    # Initialises optimiser
    optimiser = optim(model.parameters(), lr=learning_rate)

    # Sets up running loss file
    loss_file = open(loss_path, "a", encoding="utf-8")

    # Sets up epoch output
    loss = 0
    running_loss = []
    logger.info("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for epoch in t:
        for batch, true_outputs in dataloader:

            # Transfers to device (hopefully GPU)
            if isinstance(batch, list):
                local_batch = [b.float().to(device) for b in batch]
            else:
                local_batch = batch.float().to(device)
            local_outputs = true_outputs.float().to(device)

            # Model computations
            optimiser.zero_grad()
            if isinstance(batch, list):
                output = model(*local_batch)
            else:
                output = model(local_batch)
            loss = criterion(output, local_outputs)
            loss.backward()
            optimiser.step()

            running_loss.append(np.abs(loss.item() / local_outputs.mean().cpu()))

        # Displays loss
        loss = np.mean(running_loss)
        t.set_description(f"Loss: {100 * loss:.4}%")
        t.refresh()
        loss_file.write(f"{loss}\n")
        if loss < tol and epoch:  # Breaks if within tolerance
            break

    logger.info(f"Finished training with loss: {loss}")
    loss_file.close()

    return model, epoch + 1


def get_combinations(input_dict):
    """Gets the combination of model parameters

    Args:
        input_dict (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key".

    Returns:
        dict_list (int) : A list of all possible combinations.
    """

    formatted_inputs = np.array(list(input_dict.values()), dtype="object")
    meshgrid = np.meshgrid(*formatted_inputs)
    meshgrid = [grid.flatten() for grid in meshgrid]

    dict_list = []

    for i in range(len(meshgrid[0])):
        tmp_dict = {}
        for j, key in enumerate(list(input_dict.keys())):
            tmp_dict[key] = meshgrid[j][i]
        dict_list.append(tmp_dict)

    return dict_list


def batch_train(params, training_fn, node=0, max_nodes=1):
    """Performs batch training of neural network

    Args:

        params (dict) : A dictionary of the parameters and values to use in the batch training.
            Dictionary must be of the form { "key" : ["List", "of", "values"] } where "key" is a
            recognised keyword argument to the run_training() function and ["List", "of", "values"]
            are the values of the parameter "key".

        training_fn (function) : The training function to pass **params too.

        node (int, optional) : The current node to perform the training (used for parallelisation).
            Defaults to 0.
        max_nodes (int, optional) : The maximum number of nodes used in training (used for
            parallelisation).
            Defaults to 1.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    combinations = get_combinations(params)

    no_combinations = len(combinations)
    no_indexes = int(no_combinations / max_nodes - (node + 1) / max_nodes)
    indexes = np.arange(no_indexes + 1) * max_nodes + node

    for idx in indexes:
        training_fn(**combinations[idx])

    return True


def save_model_stats(filename, stats):
    """Saves model statistics to a file.

    Args:
        filename (str) : Filename of the csv file to save the stats to
        stats (dict) : A dictionary of the statistics to save.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    new_file = not os.path.exists(filename)

    dataframe = pd.DataFrame(stats, index=[0])
    dataframe.to_csv(filename, mode="a", header=new_file, index=False)

    return True


def get_key(name):
    """Gets a model key

    Args:
        name (str) : Model name.

    Returns:
        key (str) : Unique key for the model.
    """

    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")

    key = f"{name}--{date}--{str(random.randint(0,9999)).zfill(4)}"
    return key
