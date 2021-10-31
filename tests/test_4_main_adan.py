#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import pandas as pd
import matplotlib
from loguru import logger
import scipy.io

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from scripts import Main_ADAN56


def test_main():

    # Percentage tolerance
    tol = 7e-2

    # Gets the MATLAB ADAN56 variables
    filename_mat = "tests/benchmarking/ADAN56_dx=25mm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"
    nodes_var_name = "gnode"
    elems_var_name = "gelem"

    # Reads in the matlab file and assings variables
    mat_output = scipy.io.loadmat(filename_mat)
    mat_nodes = mat_output[nodes_var_name]
    mat_elems = mat_output[elems_var_name]
    mat_pres = mat_output[pres_var_name]
    mat_flow = mat_output[flow_var_name]

    # Reshapes pressure and flow into 2D arrays
    mat_pres = mat_pres.reshape(
        mat_pres.shape[0],
        mat_pres.shape[1] * mat_pres.shape[2],
        order="F",
    )
    mat_pres /= 1e4
    mat_flow = mat_flow.reshape(
        mat_flow.shape[0],
        mat_flow.shape[1] * mat_flow.shape[2],
        order="F",
    )

    # Gets the Q, P and FFR values
    Q, P, FFR, t, global_nodes, global_elems, vessel_names = Main_ADAN56.main()

    # Only looks at whole network not Windkessels
    mat_pres = mat_pres[: global_nodes[-1, -1], :]
    mat_flow = mat_flow[: global_elems[-1, -1], :]
    P = P[: global_nodes[-1, -1], :]
    Q = Q[: global_elems[-1, -1], :]

    # Gets the Max error
    pres_max = np.abs(np.max(P) - np.max(mat_pres)) / np.max(mat_pres)
    flow_max = np.abs(np.max(Q) - np.max(mat_flow)) / np.max(mat_flow)

    # Gets the RMS error
    pres_rms = np.sqrt(np.mean(((mat_pres - P) / mat_pres) ** 2, axis=1))
    flow_rms = np.sqrt(np.mean(((mat_flow - Q) / np.max(mat_flow)) ** 2, axis=1))

    # Checks results
    assert pres_max < tol
    assert flow_max < tol
    assert np.all(pres_rms < tol)
    assert np.all(flow_rms < tol)


if __name__ == "__main__":

    logger.debug("Testing main ADAN56 code...")
    test_main()
    logger.info("Main ADAN56 code passed.")
