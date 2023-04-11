#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import Parameter_Estimations as pe


def test_flow_distribution():
    """Sets up vessels in the following structure:
            ___2___
    ___1___/       \___4___
           \___3___
                   \___5___
    """

    vessel_indexes = np.array([1, 2, 3, 4, 5])
    daughters_v1 = np.array([2, 3, 0, 0, 0])
    daughters_v2 = np.array([4, 0, 0, 0, 0])
    daughters_v3 = np.array([5, 0, 0, 0, 0])

    parent_vessel_indexes = np.array([[1, 0, 0], [2, 0, 0]])
    daughter_vessel_indexes = np.array([[2, 4, 5], [3, 0, 0]])
    no_junctions = 2

    no_vessels = np.size(vessel_indexes)
    elems_per_vessel = 10
    global_nodes = np.zeros((no_vessels, 2), dtype=np.intc)
    global_nodes[:, 0] = np.arange(1, no_vessels * elems_per_vessel, elems_per_vessel)
    global_nodes[:, 1] = np.arange(
        elems_per_vessel, elems_per_vessel * no_vessels + 1, elems_per_vessel
    )

    elem_areas = np.ones(elems_per_vessel * no_vessels)
    inflow = np.ones(elems_per_vessel * no_vessels)
    rho = 10

    # Gets the values from the flow_distribution function
    (
        ratio,
        terminal,
        VB,
        R1,
        R2,
        R3,
        C1,
        C2,
    ) = pe.flow_distribution(
        parent_vessel_indexes,
        daughter_vessel_indexes,
        global_nodes,
        elem_areas,
        vessel_indexes,
        daughters_v1,
        daughters_v2,
        daughters_v3,
        no_junctions,
        inflow,
        rho,
    )

    # Hard coded true values
    tol = 1e-9
    true_ratio = np.array([1, 1 / 3, 1 / 3, 1 / 3, 1 / 3])
    true_terminal = np.array([0, 0, 1, 1, 1])
    true_R1 = np.array([2401.4722476, 2401.4722476, 2401.4722476])
    true_R2 = np.array([291421.52894832, 291421.52894832, 291421.52894832])
    true_R3 = np.array([79478.59880409, 79478.59880409, 79478.59880409])
    true_C1 = np.array([4.46089211e-08, 4.46089211e-08, 4.46089211e-08])
    true_C2 = np.array([8.92178423e-07, 8.92178423e-07, 8.92178423e-07])

    assert np.all(np.abs(ratio - true_ratio) < tol)
    assert np.all(terminal == true_terminal)
    assert np.all(VB == true_terminal)
    assert np.all(np.abs(R1 - true_R1) / true_R1 < tol)
    assert np.all(np.abs(R2 - true_R2) / true_R2 < tol)
    assert np.all(np.abs(R3 - true_R3) / true_R3 < tol)
    assert np.all(np.abs(C1 - true_C1) / true_C1 < tol)
    assert np.all(np.abs(C2 - true_C2) / true_C2 < tol)


if __name__ == "__main__":
    logger.info("Testing Parameter_Estimations.py ...")
    test_flow_distribution()
    logger.info("Parameter_Estimations.py passed! Phew.")
