"""Inverse modelling for a simple bifurcation problem to predict Young's Modulus"""

# Python Imports
import os
import sys

# Module imports
import numpy as np
import torch
import tqdm
from loguru import logger
import click

# Local imports
BASE_PATH = os.path.dirname(os.getcwd())
sys.path.append(BASE_PATH)
import haffso
from haffso import log

@log.debug
def itraining_fn(**kwargs): # pylint: disable=too-many-locals
    """Inverse training function"""

    # Model saving parameters
    model_name = kwargs.get("model_name", "simple_bifurcation_E")
    model_save_dir = kwargs.get("model_save_dir", f"/app/data/models/{model_name}")
    model_stats_file = kwargs.get("model_stats_file", f"/app/data/models/stats_{model_name}.csv")

    # Debug parameters
    loss_file = kwargs.get("loss_file", "loss.log")

    # Dataset parameters
    data_path = kwargs.get("data_path", "/data/VPD_bifurcation_E/")
    toml_file = kwargs.get("toml_file", "/data/VPD_bifurcation_E/global_model_params.toml")
    mesh_file = kwargs.get("mesh_file", "/data/VPD_bifurcation_E/global_mesh.xls")
    fields = kwargs.get("fields", "youngs_mod")
    output_dims = kwargs.get("output_dims", None)
    no_patients = kwargs.get("no_patients", 10)
    split_frac = kwargs.get("split_frac", [0.8, 0.1, 0.1])
    seed = kwargs.get("seed", 42)

    # Model parameters
    channels = kwargs.get("channels", [1, 2, 4, 8, 16])
    kernel_size = kwargs.get("kernel_size", [1, 6])
    pool_size = kwargs.get("pool_size", 2)
    pool_fn = kwargs.get("pool_fn", torch.nn.MaxPool2d)
    dense_sizes = kwargs.get("dense_sizes", [32])
    dropout_prob = kwargs.get("dropout_prob", 0.2)

    # Training parameters
    epochs = kwargs.get("epochs", 10)
    criterion = kwargs.get("criterion", torch.nn.MSELoss)
    optim = kwargs.get("optim", torch.optim.AdamW)
    learning_rate = kwargs.get("learning_rate", 1e-2)
    tol = kwargs.get("tol", 1e-4)

    # Data loader parameters
    batch_size = kwargs.get("batch_size", 1)
    shuffle = kwargs.get("shuffle", True)
    num_workers = kwargs.get("num_workers", 1)

    # Creates the model directory (if it doesn't already exists)
    os.makedirs(model_save_dir, exist_ok=True)

    # Gets the training, cv and test datasets
    patient_dir_list = np.array(haffso.nn.dataset.get_patient_dir_list(data_path, no_patients))
    split_idx = haffso.nn.dataset.split_data(no_patients, split_frac=split_frac, seed=seed)

    # Sets up the data loader
    dset = haffso.nn.dataset.Full_Field_Dataset(
            patient_dir_list[split_idx[0]],
            toml_file,
            mesh_file,
            fields=fields,
    )
    dataloader = torch.utils.data.DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
    )

    # Sets up the model
    model = haffso.nn.network.Encoder_FC(
            dset[0][0][0, :, :].shape,
            no_outputs=1,
            chs=channels,
            kernel_size=kernel_size,
            pool_size=pool_size,
            pool_fn=pool_fn,
            dense_sizes=dense_sizes,
            dropout_prob=dropout_prob,
    )

    # Trains the model
    model, epochs = haffso.nn.train.train_model(
        model,
        dataloader,
        criterion=criterion(),
        learning_rate=learning_rate,
        epochs=epochs,
        tol=tol,
        loss_file=loss_file,
        optim=optim,
    )

    # Evaluates the model
    scores = np.zeros(len(split_idx))
    for i, indexes in enumerate(split_idx):
        dset_temp = haffso.nn.dataset.Full_Field_Dataset(
                patient_dir_list[indexes],
                toml_file,
                mesh_file,
        )
        dataloader_temp = torch.utils.data.DataLoader(
                dset_temp,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
        )

        scores[i] = haffso.nn.evaluate.test_model(
            model,
            dataloader_temp,
            criterion=criterion(),
        )

    # Saves the model
    save_key = haffso.nn.train.save_model(model, model_name, model_save_dir)

    # Saves the dataset
    data_path = os.path.join(model_save_dir, f"{save_key}.hdf5")
    dset.to_hdf5(data_path)

    stats = {
        "model_filename": save_key,
        "model_save_dir" : model_save_dir,
        "data_path": f"{data_path}",
        "no_patients" : no_patients,
        "batch_size" : batch_size,
        "Image size" : f"{dset[0][0].shape}",
        "Train size" : len(split_idx[0]),
        "CV size" : len(split_idx[1]),
        "Test size" : len(split_idx[2]),
        "epochs" : epochs,
        "Loss" : criterion.__name__,
        "learning_rate" : learning_rate,
        "tolerance" : tol,
        "channels" : f"{channels}",
        "kernel_size" : f"{kernel_size}",
        "Train score" : scores[0],
        "CV score" : scores[1],
        "Test score" : scores[2],
    }
    return haffso.nn.train.save_model_stats(model_stats_file, stats)


@click.command()
@click.option("-n", "--ntask", default=0, help="Current task number")
@click.option("-m", "--max_task", default=1, help="Max number of tasks to be run at once.")
def main(ntask, max_task):
    """Main parameter tuning function"""

    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    logger.info(f"Running task {ntask+1}/{max_task}...")
    params = {
        "model_name" : ["ibif_E_test"],
        "data_path" : ["/data/VPD_bifurcation_E_2/"],
        "epochs" : [1000],
        "no_patients" : [1000],
        "learning_rate" : [1e-3],
        "batch_size" : [1],
        "loss_file" : [f"loss_{ntask}.log"],
        "fields" : ["youngs_mod"],
        "output_dims" : [[160, 160]],
        "channels" : [
            [1, 32, 64],
        ],
        "kernel_size" : [
            [3, 3],
        ],
        "pool_size" : [2],
        "pool_fn" : [torch.nn.MaxPool2d],
        "dense_sizes" : [[64, 32]],
        "dropout_prob" : [0.2],
    }
    haffso.nn.train.batch_train(
       params, node=ntask, max_nodes=max_task, training_fn=itraining_fn
    )
    logger.info(f"Task {ntask+1} completed!")

if __name__ == "__main__":
    main() # pylint: disable=no-value-for-parameter
