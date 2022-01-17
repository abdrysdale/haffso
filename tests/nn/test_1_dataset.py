#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger
import h5py

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_PATH)
from haffso.nn import dataset
from haffso.nn import train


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


if __name__ == "__main__":

    logger.debug("Testing haffso.nn.dataset module...")
    test_dataset()
    test_load_fullfield()
    logger.info("haffso.nn.dataset module passed!")
