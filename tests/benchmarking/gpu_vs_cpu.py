#! /usr/bin/env python3
"""Benchmarks GPU vs CPU for varies networks"""

# Python Imports
import os
import sys
import time
import itertools

# Module imports
import numpy as np
import torch
import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso


def benchmark_gresnet(epochs=10, num_samples=1000):
    """Benchmarks CNN AutoEncoder"""

    # Training parameters
    devices = ["cpu", "cuda:0"]
    time_dict = {}

    # Data parameters
    data_path = "/data/VPD_ADAN56_population_pruned"
    patient_dir_list = np.array(
        haffso.nn.dataset.get_patient_dir_list(
            data_path,
            num_samples,
        )
    )
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = None
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "R", "C", "Length (cm)"]
    fields = [
        "youngs_mod",
        "bpm",
        "cardiac_output",
        "vessel_length_scale",
        "pres_sys",
        "pres_pulse",
        "coefs",
    ]

    # Model parameters
    channels = [
        [5, 5, 5, 5, 8],
        [8, 8, 8, 8, 16],
        [16, 16, 16, 16, 32],
        [32, 32, 32, 32, 64],
        [64, 64, 64, 64, 128],
        [128, 128, 128, 128, 128],
    ]
    global_layers = [26, 26, 26]
    lin_init = 5
    lin_fin = [154, 1]

    for device in devices:

        # Model
        model = haffso.nn.network.GRESNet(
            channels,
            global_layers=global_layers,
            lin_init=lin_init,
            lin_fin=lin_fin,
            activation=torch.nn.functional.relu,
            device=device,
        )

        # Data
        dset = haffso.nn.dataset.GraphPressureIndex(
            patient_dir_list,
            index_col=index_col,
            daughter_cols=daughter_cols,
            weight_col=weight_col,
            mesh_cols=mesh_cols,
            fields=fields,
            device=device,
        )
        data = torch.utils.data.DataLoader(
            dset,
            batch_size=len(dset),
            shuffle=False,
        )
        inputs, targets = next(iter(data))

        criterion = torch.nn.MSELoss()
        optim = torch.optim.Adam(model.parameters())
        time_dict[device] = time.time()

        for _ in tqdm.trange(epochs):
            # Sample training run
            optim.zero_grad()
            outputs = model(*inputs)
            loss = criterion(outputs, targets)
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

    num_epochs = [1, 2, 4]
    num_samples = [2**b for b in range(4, 15)]

    # Clears the csv file
    file_name = "tests/benchmarking/cpu_vs_gpu.csv"
    with open(file_name, "w", encoding="utf-8") as file:
        file.write("Number of samples,Epochs,Time (s),Device\n")

    # Sets up the csv file
    for epoch, sample in list(itertools.product(num_epochs, num_samples)):
        time_dict = benchmark_gresnet(epochs=epoch, num_samples=sample)

        with open(file_name, "a", encoding="utf-8") as file:
            file.write(f"{sample},{epoch},{time_dict['cpu']},cpu\n")
            file.write(f"{sample},{epoch},{time_dict['cuda:0']},gpu\n")


if __name__ == "__main__":
    sweep()
