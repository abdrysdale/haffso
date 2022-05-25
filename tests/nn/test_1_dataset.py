#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import torch
from loguru import logger
import h5py

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from haffso.nn import dataset
from haffso.nn import train


def test_multiarg_collate():

    inputs = (torch.rand(4), torch.rand(1), torch.rand(1))
    outputs = torch.rand(1)
    sample = (inputs, outputs)
    batch = [sample, sample, sample]
    collated_batch = dataset.multiarg_collate(batch)

    assert torch.all(collated_batch[0][0] - inputs[0] == 0)
    assert torch.all(collated_batch[0][1] - inputs[1] == 0)
    assert torch.all(collated_batch[0][2] - inputs[2] == 0)
    assert torch.all(collated_batch[1] - outputs == 0)


def test_dataset():

    patient_dirs = ["data/VPD_ADAN56/patient_08", "data/VPD_ADAN56/patient_09"]
    global_model_params = "data/VPD_ADAN56/global_model_params.toml"
    global_mesh_path = "data/VPD_ADAN56/global_mesh.xls"

    # Tests loading
    dset = dataset.Pointwise_Dataset(
        patient_dirs, global_model_params, global_mesh_path
    )

    solns = os.path.join(patient_dirs[0], "solution.hdf5")
    with h5py.File(solns, mode="r") as f:
        v_pos = np.array(f["global_elems"][:])
        v_pos[:, 0] -= 1
        P1 = np.array(f["P"][: v_pos[-1, 1], :])

    solns = os.path.join(patient_dirs[-1], "solution.hdf5")
    with h5py.File(solns, mode="r") as f:
        v_pos = np.array(f["global_elems"][:])
        v_pos[:, 0] -= 1
        P2 = np.array(f["P"][: v_pos[-1, 1], :])

    # Tests total size
    ttl_no_samples = P1.size + P2.size
    assert ttl_no_samples == len(dset)

    # Tests items
    _, output = dset[0]
    output *= dset.var_stdev
    output += dset.var_mean
    assert P1[0, 0] == output
    _, output = dset[1]
    output *= dset.var_stdev
    output += dset.var_mean
    assert P1[0, 1] == output

    # Tests last entry
    _, output = dset[-1]
    output *= dset.var_stdev
    output += dset.var_mean
    assert P2[-1, -1] == output


def test_load_fullfield():
    """Tests loading of fullfield data from hdf5"""

    dset_path = "tests/test_data/dset.hdf5"
    dset = dataset.fullfield_from_hdf5(
        dset_path,
        patient_dir_list=["tests/test_data/patient_0001"],
        global_model_params_path="data/VPD_bifurcation_E/global_model_params.toml",
        global_mesh_path="data/VPD_bifurcation_E/global_mesh.xls",
    )

    assert dset[0]


def test_interpolate_image():

    tol = 1e-12

    x = np.arange(2, 11, 2)
    y = np.arange(2, 21, 2)
    image = np.zeros((y.size, x.size))
    image += x
    image *= y[:, None]
    new_dims = [19, 9]

    new_image = dataset.interpolate_image(image, new_dims)

    x_co = np.arange(2, 11)
    y_co = np.arange(2, 21)
    correct_output = np.zeros((y_co.size, x_co.size))
    correct_output += x_co
    correct_output *= y_co[:, None]

    assert np.all(np.abs(new_image - correct_output) < tol)


if __name__ == "__main__":

    logger.debug("Testing haffso.nn.dataset module...")
    test_multiarg_collate()
    test_dataset()
    test_load_fullfield()
    test_interpolate_image()
    logger.info("haffso.nn.dataset module passed!")
