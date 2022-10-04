"""Benchmarks GPU vs CPU for varies networks"""
#! /usr/bin/env python3

# Python Imports
import os
import sys
import time

# Module imports
import torch
import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def benchmark_cnn_autoencoder():

    # Training parameters
    epochs = 1000
    num_samples = 1000
    devices = ["cpu", "cuda:0"]
    time_dict = {}

    # Model parameters
    num_features = 128
    channels = [4, 16, 32, 8]
    kernel_size = 3
    pool_kernel_size = 2
    encoded_size = 0.99

    for device in devices:

        data = torch.rand((num_samples, channels[0] * num_features), device=device)

        model = haffso.nn.network.CNN1DAutoEncoder(
            channels,
            kernel_size,
            encoded_size,
            num_features * channels[0],
            pool_kernel_size=pool_kernel_size,
            device=device,
        )

        criterion = torch.nn.MSELoss()
        optim = torch.optim.Adam(model.parameters())
        time_dict[device] = time.time()

        for _ in tqdm.trange(epochs):

            # Sample training run
            optim.zero_grad()
            output = model(data)
            loss = criterion(output, data)
            loss.backward()
            optim.step()

        time_dict[device] = time.time() - time_dict[device]

    for device in devices:
        print(
            f"{device}:\t{time_dict[device]:.4f} ({epochs} epochs, {num_samples} samples)"
        )


if __name__ == "__main__":
    benchmark_cnn_autoencoder()
