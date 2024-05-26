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


# Code snippet taken from: https://stackoverflow.com/a/71164113
def nottest(obj):
    """Masks an object from pytest"""
    obj.__test__ = False
    return obj


@nottest
def test_data_properties(dset):
    # Tests if methods exist in the dataset
    assert dset[0] is not None
    assert len(dset) is not None
    assert dset.get_input_size() is not None
    assert dset.get_norm_input() is not None
    assert dset.to_hdf5("/dev/null") is not None

    # Tests if attributes exist in the dataset
    assert dset.target_mids is not None
    assert dset.target_ranges is not None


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


def test_rawdata():
    patient_dirs = ["tests/test_data/patient_0001"]
    dset = dataset.RawData(patient_dirs)

    # Picks some values to check everything is okay
    assert np.all(dset[0]["mesh"]["Vessel"] == np.arange(1, 5))
    assert dset[0]["params"]["rho"] == 1.040
    assert dset[0]["params"]["bpm"] == 70
    assert dset[0]["solns"]["t"][0] == 0
    assert dset[0]["solns"]["t"][-1] == 0.86
    assert dset[0]["solns"]["P"][0, 0] == 10
    assert dset[0]["solns"]["P"][-1, -1] == 0.004363003262915135

    def_r_val = 0
    def_c_val = 1e-2
    dset = dataset.RawData(
        patient_dirs,
        default_r_val=def_r_val,
        default_c_val=def_c_val,
        default_r_col="R",
        default_c_vol="C",
        use_beta=True,
    )
    assert np.all(dset[0]["mesh"]["R"] >= 0)
    assert np.all(dset[0]["mesh"]["C"] >= 0)

    assert np.all(dset[0]["mesh"]["R"].iloc[:2] == def_r_val)
    assert np.all(dset[0]["mesh"]["C"].iloc[:2] == def_c_val)


def test_graph_data():
    # Weighted edges
    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "Z", "R", "C"]

    dset = dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=True,
    )
    test_data_properties(dset)

    # Tests normalised output
    (_, adj_norm), adj = dset[0]
    assert torch.all(adj_norm == adj)

    # Tests un-normalised output
    dset = dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=False,
    )
    (_, adj_norm), adj = dset[0]
    assert torch.any(adj_norm != adj)

    # Binary edges
    weight_col = None

    dset = dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
    )
    test_data_properties(dset)

    _, adj = dset[0]
    assert torch.all(adj[adj > 0.5] == 1)
    assert torch.all(adj[adj <= 0.5] == 0)

    dset = dataset.GraphData(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        use_beta=True,
        use_area=True,
    )
    assert dset[0]
    test_data_properties(dset)


def test_pointwise_graph_data():
    # Weighted edges
    patient_dirs = ["tests/test_data/patient_0001"]
    index_col = "Vessel"
    daughter_cols = ["Daughter 1", "Daughter 2", "Daughter 3"]
    weight_col = "Length (cm)"
    mesh_cols = ["Initial radius (cm)", "Final radius (cm)", "Z", "R", "C"]
    fields = ["youngs_mod", "bpm", "fs_w", "fs_a", "fs_b"]

    dset = dataset.GraphPressureIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=False,
    )
    test_data_properties(dset)

    (feat, adj), pres = dset[0]
    assert pres.shape[0] == feat.shape[0]
    assert pres.shape[1] == 1

    dset = dataset.GraphResistivityIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=False,
    )
    test_data_properties(dset)

    (feat, adj), res = dset[0]
    assert res.shape[0] == feat.shape[0]
    assert res.shape[1] == 1

    dset = dataset.GraphPulsatilityIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=False,
    )
    test_data_properties(dset)

    (feat, adj), pi = dset[0]
    assert pi.shape[0] == feat.shape[0]
    assert pi.shape[1] == 1

    dset = dataset.GraphPressurePulsatilityIndex(
        patient_dirs,
        index_col=index_col,
        daughter_cols=daughter_cols,
        weight_col=weight_col,
        mesh_cols=mesh_cols,
        norm_output=False,
    )
    test_data_properties(dset)

    (feat, adj), ppi = dset[0]
    assert ppi.shape[0] == feat.shape[0]
    assert ppi.shape[1] == 1


def test_distance_matrix_mesh():
    patient_dirs = ["tests/test_data/patient_0001"]
    channels = "Length (cm)"
    dset = dataset.DistanceMatrixMesh(channels, patient_dirs)
    test_data_properties(dset)


def test_pointwise_metaencoder_data():
    patient_dirs = ["tests/test_data/patient_0001"]
    mesh_cols = ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"]
    inflow_fields = ["fs_a", "fs_b", "fs_w"]
    dset = dataset.PointwiseMetaEncoderData(
        patient_dirs,
        mesh_cols=mesh_cols,
        inflow_fields=inflow_fields,
    )

    # Tests method and attributes
    test_data_properties(dset)

    # Picks some values to check everything is okay
    assert len(dset[0][0]) == 6  # Model parameters, inflow and mesh, vessel, x_pos, t
    assert dset[0][0][0][0] == 2.5  # dx value
    assert dset[0][0][1][0] == 6.3960  # Length of initial vessel segment
    assert dset[0][0][2][0] == 7.4413765495  # First Fourier coefficient in inflow
    assert dset[0][1] == 10  # Pressure value at x=0 t=0
    assert dset[172][1] == 10  # Pressure value at x=0 t=172
    assert dset[1211][1] == 10.129556506397376  # Pressure value at x=7 t=0
    assert dset[1211][0][3] == 2  # Vessel
    assert dset[1211][0][4] == 0.5  # Axial position
    assert dset[1211][0][5] == 0  # t


def test_autoencoder_data():
    # Loads a test patient
    patient_dirs = ["tests/test_data/patient_0001"]
    mesh_cols = ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"]
    inflow_fields = ["fs_a", "fs_b", "fs_w"]
    dset = dataset.AutoEncoderDataset(
        patient_dirs,
        mesh_cols=mesh_cols,
        inflow_fields=inflow_fields,
    )

    # Tests methods and attributes
    test_data_properties(dset)

    # Picks some values to check everything is okay
    assert len(dset[0]) == 3  # Model parameters, inflow and mesh
    assert dset[0][0][0] == 2.5  # dx value
    assert dset[0][1][0] == 6.3960  # Length of initial vessel segment
    assert dset[0][2][0] == 7.4413765495  # First Fourier coefficient in inflow

    # Tests the indexing
    dset = dataset.AutoEncoderDataset(
        patient_dirs,
        index=0,
        mesh_cols=mesh_cols,
        inflow_fields=inflow_fields,
    )
    assert dset[0][0] == 2.5  # dx value
    dset = dataset.AutoEncoderDataset(
        patient_dirs,
        index="params",
        mesh_cols=mesh_cols,
        inflow_fields=inflow_fields,
    )
    assert dset[0][0] == 2.5  # dx value


def test_dataset():
    patient_dirs = ["data/VPD_ADAN56/patient_08", "data/VPD_ADAN56/patient_09"]
    mesh_cols = ["Length (cm)", "Initial radius (cm)", "Final radius (cm)", "R", "C"]

    # Tests loading
    dset = dataset.PointwisePresData(
        patient_dirs,
        mesh_cols=mesh_cols,
    )

    # Tests methods and attributes
    test_data_properties(dset)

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
    assert P1[0, 0] == output
    _, output = dset[1]
    assert P1[0, 1] == output

    # Tests last entry
    _, output = dset[-1]
    assert P2[-1, -1] == output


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
    test_rawdata()
    test_distance_matrix_mesh()
    test_graph_data()
    test_pointwise_graph_data()
    test_pointwise_metaencoder_data()
    test_autoencoder_data()
    test_multiarg_collate()
    test_dataset()
    test_interpolate_image()
    logger.info("haffso.nn.dataset module passed!")
