"""Benchmarks GPU vs CPU for varies networks"""
#! /usr/bin/env python3

# Python Imports
import os
import sys
import time
import itertools

# Module imports
import torch
import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def benchmark_cnn_autoencoder(epochs=1000, num_samples=1000):
    """Benchmarks CNN AutoEncoder"""

    # Training parameters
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
    return time_dict


def sweep():
    """Sweeps over benchmarking

    This takes a long time!
    """

    num_epochs = [10, 100, 1000]
    num_samples = [2**b for b in range(4, 15)]

    # Clears the csv file
    file_name = "tests/benchmarking/cpu_vs_gpu.csv"
    with open(file_name, "w", encoding="utf-8") as file:
        file.write("Number of samples,Epochs,Time (s),Device\n")

    # Sets up the csv file
    for epoch, sample in list(itertools.product(num_epochs, num_samples)):
        time_dict = benchmark_cnn_autoencoder(epochs=epoch, num_samples=sample)

        with open(file_name, "a", encoding="utf-8") as file:
            file.write(f"{sample},{epoch},{time_dict['cpu']},cpu\n")
            file.write(f"{sample},{epoch},{time_dict['cuda:0']},gpu\n")


if __name__ == "__main__":
    sweep()
