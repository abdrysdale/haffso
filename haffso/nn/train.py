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
import hydra
from omegaconf import DictConfig, OmegaConf


class Trainer:
    """A class to handle the neural network training"""

    def __init__(self, cfg: DictConfig):
        """
        Args:
            cfg (DictConfig) : An omegaconf DictConfig object containing.
        """
        self.cfg = cfg

        # Placeholder attributes
        self.patient_dir_list = []

    def _init_file(self):

        file = self.cfg.file

        # Makes the model_save_dir if needed
        os.makedirs(self.cfg.file.save_dir, exist_ok=True)

        # Gets the save key
        file.save_key = get_key(file.name)

        # Gets the path name for the loss file
        file.running_loss_path = os.path.join(
            file.save_dir, f"{file.save_key}_running_loss.csv"
        )

        # Gets the path name for the dataset and patient lists
        file.data_path = os.path.join(file.save_dir, f"{file.save_key}.hdf5")
        file.train_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_train_patients.npy"
        )
        file.cv_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_cv_patients.npy"
        )
        file.test_patients_path = os.path.join(
            file.save_dir, f"{file.save_key}_test_patients.npy"
        )

        file.model_path = os.path.join(file.save_dir, f"{file.save_key}.pth")
        file.model_saved = False

    def _init_data(self):
        """Initialises the dataloader"""

        data = self.cfg.data

        # Gets a list of patient directories
        patient_dir_list = np.array(
            haffso.nn.dataset.get_patient_dir_list(
                data.path,
                data.num_patients,
            )
        )
        split_indexes = haffso.nn.dataset.split_data(
            len(patient_dir_list),
            split_frac=data.split_frac,
            seed=data.seed,
        )

        # Gets the data loader
        Dataset = get_dataset_class(data.class_name)
        dset = Dataset(
            patient_dir_list[split_indexes[0]],
            mesh_cols=data.mesh_cols,
            fields=data.param_fields,
            patients_in_RAM=data.patients_in_ram,
            **data.dset_kwargs,
        )
        self.dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=data.batch_size,
            shuffle=data.shuffle,
            num_workers=data.num_workers,
        )

        # Gets key values
        data.num_features = dset.get_input_size()
        data.mid, data.range = dset.get_norm_input()
        data.output_mid = dset.target_mids
        data.output_ranges = dset.target_ranges

        # Gets data used
        data.train_size = len(split_indexes[0])
        data.cv_size = len(split_indexes[1])
        data.test_size = len(split_indexes[2])

        np.save(self.cfg.file.train_patients_path, patient_dir_list[split_indexes[0]])
        np.save(self.cfg.file.cv_patients_path, patient_dir_list[split_indexes[1]])
        np.save(self.cfg.file.test_patients_path, patient_dir_list[split_indexes[2]])

        # Saves the training data
        dset.to_hdf5(self.cfg.file.data_path)

    def _init_model(self):

        model = self.cfg.model
        data = self.cfg.data

        # Formats the model layers
        if model.layers[0] != data.num_features:
            model.layers.insert(0, data.num_features)

        # Gets the model class

    def _init_train(self):

        train = self.cfg.train

        # Gets the optimiser

        # Gets the criterion

        # Placeholders for training score and time
        train.train_score = 1e9
        train.cv_score = 1e9
        train.test_score = 1e9
        train.train_time = 1e9

    def _init_database(self):

        file = self.cfg.file

        # Creates the database
        table_dict = get_table_dict(flat_cfg(self.cfg))
        self.database = haffso.nn.evaluate.StatsDB(
            file.database,
            table_name=file.name,
            table_dict=get_table_dict,
        )

        # Adds current stats to database
        database.add(flat_cfg(self.cfg))

    def run(self):

        self._init_data()
        self._init_model()
        self._init_train()
        self._init_database()

        # Loads the model from the database

        # Get remain epochs to train

        # Starts training timer

        # Trains (with checkpoints)

        # Saves the model
        torch.save(model.state_dict(), self.cfg.file.model_path)
        self.cfg.file.model_saved = True

        # Get actual epochs trained for

        # Evaluate the model

        # Updates the database with the model scores


def flat_cfg(cfg):
    """Flattens a OmegaConf object into a single dictionary"""
    cfg_flat_dict = pd.json_normalize(
        OmegaConf.to_container(cfg, resolve=True), sep="-"
    ).to_dict(orient="records")
    return cfg_flat_dict


def get_table_dict(cfg_flat_dict):
    """Gets an SQL table dictionary from a flattened dictionary"""

    table_dict = {"rowid": "INTEGER UNIQUE"}

    for key in list(cfg_flat_dict.keys()):
        if isinstance(cfg_flat_dict[key], int):
            _type = "INTEGER"
        elif isinstance(cfg_flat_dict[key], float):
            _type = "REAL"
        elif isinstance(cfg_flat_dict[key], bool):
            _type = "BOOL"
        else:
            _type = "TEXT"

        table_dict[key] = _value

    return table_dict


def get_dataset_class(name):
    """Returns the dataset class from a given name

    Args:
        name (str) : The name of the dataset class.

    Returns:
        dset_class (haffso.nn.dataset class) : The selected dataset class.
    """

    implimented_classes = {
        "FourierPressureData": haffso.nn.dataset.FourierPressureData,
    }

    if name in list(implimented_classes.keys()):
        return implimented_classes[name]
    else:
        logger.error(f"The name {name} has not been assigned to a dataset class yet.")
        raise NotImplementedError("Dataset class not found")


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


@hydra.main(
    version_base=None, config_path="../../config", config_name="4bif_pres_fourier"
)
def run(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    print(flat_cfg(cfg))


if __name__ == "__main__":
    run()
