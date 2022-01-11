#! /usr/bin/env python
"""Trains a neural network to replace the physics solver."""

# Python Imports
import os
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
from loguru import logger


class CombinationState:
    """Combination state to keep track of parameter combinations"""

    def __init__(self, param_dict):
        """Combination state to keep track of parameter combinations

        Args:
            param_dict (dict) : A dictionary of parameters to get the combinations for.
        """

        self.param_dict = param_dict
        self.key_lens = [len(param_dict[key]) for key in param_dict.keys()]
        self.ttl_lens = np.prod(self.key_lens)
        self.state = [0 for _ in self.key_lens]

    def next_state(self):
        """Gets the next item in the state"""

        for i, length in enumerate(self.key_lens):
            self.state[i] += 1
            if self.state[i] >= length:
                self.state[i] = 0
            else:
                return self.state

        # Loops back to original value
        self.state = [0 for _ in self.key_lens]
        return self.state

    def get_combinations(self):
        """Gets the combinations of the all the parameters"""

        param_combinations = []
        for _ in range(self.ttl_lens):
            temp_dict = {}
            for k, key in enumerate(self.param_dict.keys()):
                temp_dict[key] = self.param_dict[key][self.state[k]]
            param_combinations.append(temp_dict)

            self.next_state()
        return param_combinations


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
    loss_file = kwargs.get("loss_file", "loss.log")
    optim = kwargs.get("optim", torch.optim.AdamW)

    # Checks if cuda is available
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using {} device", device)

    # Transfers the model to the device
    model = model.to(device)

    # Initialises optimiser
    optimiser = optim(model.parameters(), lr=learning_rate)

    # Sets up epoch output
    loss = 0
    running_loss = 0
    with open(loss_file, "w") as file:
        pass
    loss_log = open(loss_file, "a", buffering=1)

    logger.info("Training model...")
    t = tqdm.trange(epochs, desc=f"Calculating loss...")
    for epoch in t:
        for _, (X, Y) in enumerate(dataloader):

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
    logger.info(f"Finished training with loss: {loss}")

    return model, epoch + 1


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

    state = CombinationState(params)
    combinations = state.get_combinations()

    no_combinations = state.ttl_lens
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


def save_model(model, model_name, model_save_dir):
    """Saves the model to a hdf5 file.

    Args:
        model (torch.nn.Module) : A pytorch model.
        model_name (str) : The model name.
        model_save_dir (str) : The model_path.

    Returns:
        save_key (str) : The saved filename without the file extension.
    """
    logger.debug("Saving model...")
    date = datetime.datetime.now()
    date = re.sub(" ", "_", f"{date}")
    date = re.sub(":", "-", f"{date}")
    model_path = os.path.join(model_save_dir, f"{date}_{model_name}.pth")
    torch.save(model, model_path)

    return f"{date}_{model_name}"
