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

    ### No basis in training ###
    # Gets the dataset
    num_coefs = 4
    patient_dirs = ["/app/tests/test_data/patient_0001"]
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
        patients_in_RAM=1,
        num_coefs=num_coefs,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=1,
        shuffle=True,
        num_workers=1,
    )
    batch = list(dataloader)[0]

    # Sets up the neural network
    layers = [dset.get_input_size(), dset.get_input_size(), num_coefs]
    model = haffso.nn.network.FourierNet(layers, use_basis_in_training=False)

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

    ### Using a basis function during training ###
    # In general this isn't a good idea as backprop has to be done through both models

    # Redefines data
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
        patients_in_RAM=1,
        num_coefs=None,
    )
    dataloader = torch.utils.data.DataLoader(
        dset,
        batch_size=1,
        shuffle=True,
        num_workers=1,
    )
    batch = list(dataloader)[0]

    # Redefines the neural network
    layers = [dset.get_input_size(), dset.get_input_size(), num_coefs]
    model = haffso.nn.network.FourierNet(layers, use_basis_in_training=True)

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
        # test_vars_change=True,
        test_nan_vals=True,
        test_inf_vals=True,
    )


def test_CNNBlock():

    num_samples = 1
    in_channels = 1
    out_channels = 16

    ### 2D Convolutional Blcok ###

    # Sets up the inputs and outputs
    inputs = torch.rand((num_samples, 100, 100))
    outputs = torch.rand(num_samples)
    batch = (inputs, outputs)

    # Sets up the neural network
    model = haffso.nn.network.CNNBlock(in_channels, out_channels)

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

    ### 1D Convolutional Blcok ###

    # Sets up the inputs and outputs
    inputs = torch.rand((num_samples, 100))
    outputs = torch.rand(num_samples)
    batch = (inputs, outputs)

    # Sets up the neural network
    model = haffso.nn.network.CNNBlock(in_channels, out_channels, dim=1)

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


def test_MeshCNN():

    # Defines test properties
    num_samples = 10
    num_features = 6
    num_segments = 77

    conv_kernel_size = 3
    pool_kernel_size = 2
    pool_kwargs = {"stride": 2}

    # Sets up the inputs and outputs
    inputs = torch.rand((num_samples, 1, num_segments, num_features))
    outputs = torch.rand(num_samples)
    batch = (inputs, outputs)

    # Sets up the neural network
    model = haffso.nn.network.MeshCNN(
        init_kernel_width=num_features,
        conv_kernel_size=conv_kernel_size,
        pool_kernel_size=pool_kernel_size,
        pool_kwargs=pool_kwargs,
    )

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


if __name__ == "__main__":
    logger.debug("Testing neural network classes...")
    test_fourier()
    test_CNNBlock()
    test_MeshCNN()
    logger.info("Neural network classes have all been tested!")
