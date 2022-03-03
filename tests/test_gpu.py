"""Tests the availability of the gpu exposed to torch"""

#! /usr/bin/env python

# Python imports
import os
import sys
import time

# Module imports
import torch
import numpy as np
from loguru import logger
from tqdm import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def main():
    """Prints some key stats about the GPU

    No assertions as GPU may not be available on all host devices

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    logger.info(f"Pytorch version: {torch.__version__}")
    logger.info(f"Cuda available? {torch.cuda.is_available()}")
    logger.info(f"Torch built against cuda version {torch.version.cuda}")

    model_dict = {
        "no_features": 43,
        "out_features": 1,
        "hidden_size": 1000,
        "hidden_layers": 20,
        "dropout_prob": 0,
    }
    data_dict = {
        "data_path": "/data/VPD_bifurcation/",
        "toml_file": "/data/VPD_bifurcation/global_model_params.toml",
        "mesh_file": "/data/VPD_bifurcation/global_mesh.xls",
        "no_patients": 100,
        "batch_size": 1024,
        "shuffle": True,
        "num_workers": 8,
    }
    train_dict = {
        "criterion": torch.nn.MSELoss(),
        "learning_rate": 1e-3,
        "epochs": 10,
        "optim": torch.optim.AdamW,
    }
    logger.info(f"{model_dict}\n{data_dict}\n{train_dict}")

    model = get_model(**model_dict)
    dataloader = get_dataloader(**data_dict)

    logger.info("Training on CPU...")
    cpu_t0 = time.time()
    train(model, dataloader, "cpu", **train_dict)
    cpu_t1 = time.time()

    if torch.cuda.is_available():
        logger.info("Training on GPU...")
        gpu_t0 = time.time()
        train(model, dataloader, "cuda", **train_dict)
        gpu_t1 = time.time()

    logger.info(f"\nCPU: {cpu_t1 - cpu_t0}s" f"\nGPU: {gpu_t1 - gpu_t0}s")

    return True


def get_dataloader(**kwargs):

    data_path = kwargs.get("data_path", "/data/VPD_bifurcation/")
    toml_file = kwargs.get(
        "toml_file", os.path.join(data_path, "global_model_params.toml")
    )
    mesh_file = kwargs.get("mesh_file", os.path.join(data_path, "global_mesh.xls"))
    no_patients = kwargs.get("no_patients", 10)
    batch_size = kwargs.get("batch_size", 1024)
    shuffle = kwargs.get("shuffle", True)
    num_workers = kwargs.get("num_workers", 8)

    # Sets up data loader
    patient_dir_list = np.array(
        haffso.nn.dataset.get_patient_dir_list(data_path, no_patients)
    )
    dset = haffso.nn.dataset.Pointwise_Dataset(
        patient_dir_list,
        toml_file,
        mesh_file,
        patients_in_RAM=no_patients,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    return dataloader


def get_model(**kwargs):

    no_features = kwargs.get("no_features", 43)
    out_features = kwargs.get("out_features", 1)
    hidden_size = kwargs.get("hidden_size", None)
    hidden_layers = kwargs.get("hidden_layers", 5)
    dropout_prob = kwargs.get("dropout_prob", 0)

    model = haffso.nn.network.FFNN(
        no_features=43,
        out_features=1,
        hidden_size=None,
        hidden_layers=5,
        dropout_prob=0,
    )

    return model


def train(model, dataloader, device, **kwargs):

    criterion = kwargs.get("criterion", torch.nn.MSELoss())
    learning_rate = kwargs.get("learning_rate", 1e-3)
    epochs = kwargs.get("epochs", 100)
    optim = kwargs.get("optim", torch.optim.AdamW)

    model = model.to(device)

    optimiser = optim(model.parameters(), lr=learning_rate)

    for _ in tqdm(range(epochs)):
        for (X, Y) in dataloader:
            local_batch = X.float().to(device)
            local_labels = Y.float().to(device)

            optimiser.zero_grad()
            output = model(local_batch)
            loss = criterion(output, local_labels)
            loss.backward()
            optimiser.step()

    return model


if __name__ == "__main__":
    main()
