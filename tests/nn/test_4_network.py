"""Tests for Neural Network Classes"""
#! /usr/bin/env python3

# Python Imports
import os
import sys

# Module imports
import torch
from loguru import logger
from tinytorchtest import tinytorchtest as ttt

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def test_fourier():

    # Gets the dataset
    num_patients = 10
    data_path = "/data/VPD_bifurcation/"
    patient_dirs = haffso.nn.dataset.get_patient_dir_list(data_path, num_patients)
    dset = haffso.nn.dataset.FourierPressureData(
        patient_dirs,
        mesh_cols=["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"],
        fields=[
            "youngs_mod",
            "fs_a",
            "fs_b",
            "fs_w",
            "bpm",
            "vessel_length_scale",
            "pres_sys",
        ],
        patients_in_RAM=num_patients,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=2,
        shuffle=True,
        num_workers=1,
        collate_fn=haffso.nn.dataset.multiarg_collate,
    )
    batch = [item for item in dataloader][0]

    # Sets up the neural network
    layers = [dset.get_input_size(), dset.get_input_size(), 4]
    model = haffso.nn.network.FourierNet(layers)

    # Now for the loss function and optimiser
    loss = torch.nn.MSELoss()
    optim = torch.optim.Adam(model.parameters())

    # Run a tiny test
    test = ttt.TinyTorchTest(
        model,
        loss,
        optim,
        batch,
        device="cpu",
        supervised=True,
        seed=42,
    )
    test.test(
        test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )

    # Tests with training function
    haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=loss,
        learning_rate=1e-2,
        epochs=3,
        tol=0,
        optim=torch.optim.AdamW,
        loss_path="/dev/null",
    )


if __name__ == "__main__":
    logger.debug("Testing neural network classes...")
    test_fourier()
    logger.info("Neural network classes have all been tested!")
