#! /usr/bin/env python
"""CLI debugger"""

# Python imports
import os
import sys
import argparse

# Module imports
import numpy as np
import scipy.io
import matplotlib
import matplotlib.pyplot as plt
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import src

# Sets use of graphical backend for matplotlib
matplotlib.use("TKAgg")

# Class for the network object.
class network_variables:
    """Class to store the network variables

    Args:
        Q (ndarray) : The calculated flows accross the network.
        P (ndarray) : The calculated pressures accross the network.
        t(ndarray) : The time axis for the network.
        global_nodes (ndarray) : The global start and end nodes for each vessel.
        vessel_names (ndarray) : The names of the vessels.

    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    def __init__(self, Q, P, t, global_nodes, vessel_names):

        # Assigns the variables to internal properties
        self.Q = Q
        self.P = P
        self.t = t
        self.global_nodes = global_nodes
        self.vessel_names = vessel_names

        return True


# Reads in "true" network values
def get_true_network_values(filename):
    """Gets the true network values from a file.

    Args:
        filename (str) : The filename for the true network values.

    Returns:
        true_value_array (ndarry) : A 1D numpy array, of the true network values.
    """

    filetype = filename.split(".")[-1]

    if filetype == "mat":
        return scipy.io.loadmat(filename_true_values)

    else:
        logger.critical(f"{filetype} isn't supported right now!")
        raise ValueError


# Calculates network values from main script
def get_network_values(main_function):
    """Gets the calculated network values.

    Args:
        main_function (function) : The main function that calculates network pressures etc.

    Returns:
        flows (ndarray) : The calculated flows accross the network.
        pressures (ndarray) : The calculated pressures accross the network.
        time (ndarray) : The time axis for the network.
        global_nodes (ndarray) : The global start and end nodes for each vessel.
        vessel_names (ndarray) : The names of the vessels.
    """

    # Gets the network values from the main file.
    flows, pressures, FFR, time, global_nodes, vessel_names = main_function()
    return flows, pressures, FFR, time, global_nodes, vessel_names


# Initialises variables
def init_variables(
    main_function,
    true_value_filename_pres,
    true_value_filename_flow,
):
    """Initialises the true and calculated network variables.

    Args:
        main_function (function) : The main function that calculates network pressures etc.
        true_value_filename_pres (str) : The filename for the true network pressure values.
        true_value_filename_flow (str) : The filename for the true network flow values.

    Returns:
        network_vals_true (obj) : A network_variables object of the true values.
        network_vals_calc (obj) : A network_variables object of the calculated values.
    """

    # Gets the calculated network values
    (
        flows,
        pressures,
        FFR,
        time,
        global_nodes,
        vessel_names,
    ) = get_network_values(main_function)

    # Sets up the network values for the calculated network
    network_vals_calc = network_variables(
        flows,
        pressures,
        time,
        global_nodes,
        vessel_names,
    )

    # Gets the true network values
    true_pres = get_true_network_values(true_value_filename_pres)
    true_flow = get_true_network_values(true_value_filename_flow)

    # Sets up the network values for the true network
    # TODO: Don't assume a shared time axis and global_nodes
    network_vals_true = network_variables(
        true_flow,
        true_pres,
        time,
        global_nodes,
        vessel_names,
    )

    return network_vals_true, network_vals_calc


# Creates a comparison plot
def comparison_plot(network_vals_true, network_vals_calc):
    """Displays a comparison plot of two networks.

    Args:
        network_vals_true (obj) : A network_variables object of the true values.
        network_vals_calc (obj) : A network_variables object of the calculated values.
    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Pressures
    plt.subplot(1, 2, 1)
    plt.plot(network_vals_true.t, network_vals_true.P, label="True")
    plt.plot(network_vals_calc.t, network_vals_calc.P, label="Calculated")
    plt.title("Pressure")
    plt.xlabel("Time (s)")
    plt.ylabel("Pressure (kPa)")
    plt.legend()

    # Flows
    plt.subplot(1, 2, 2)
    plt.plot(network_vals_true.t, network_vals_true.Q, label="True")
    plt.plot(network_vals_calc.t, network_vals_calc.Q, label="Calculated")
    plt.title("Flow")
    plt.xlabel("Time (s)")
    plt.ylabel("Flow (m/s)")
    plt.legend()

    # Displays plot
    plt.show()


# Calculates some standard metrics
def metrics(x):
    """Calculates some default array metrics

    Args:
        x (ndarray) : A numpy to array to calculate some metrics for.

    Returns:
        mean (float) : Arithmetic mean of x.
        lw_mean (float) : Arithmetic mean of exp(-x).
        sw_mean (float) : Arithmetic mean of exp(x)
        min (float) : Minimum of x.
        max (float) : Maximum of x.
        stdev (float) : Standard deviation of x.
        shape (int) : Shape of x.
        dtype (dtype) : Data type of x.
    """

    return (
        np.mean(x),
        np.mean(np.exp(-x)),
        np.mean(np.exp(x)),
        np.min(x),
        np.max(x),
        np.stdev(x),
        x.shape,
        x.dtype,
    )


# Displays some comparison metrics for the two networks.
def comparison_metrics(network_vals_true, network_vals_calc, node_boundaries=[0, -1]):
    """
    Args:
        network_vals_true (obj) : A network_variables object of the true values.
        network_vals_calc (obj) : A network_variables object of the calculated values.
        node_boundaries (list) : A list of ints of the vessel boundaries.
            Defaults to [0, -1] (whole network).
    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # True pressure
    (
        pres_mean_true,
        pres_lw_mean_true,
        pres_sw_mean_true,
        pres_min_true,
        pres_max_true,
        pres_stdev_true,
        pres_shape_true,
        pres_dtype_true,
    ) = metrics(network_vals_true.P[node_boundaries[0] : node_boundaries[1]])

    # Calculated presure

    # True flow

    # Calculated flow

    # Display results


# Lists vessel names and indexes along with commands

# Main loop for one shot queries

# Main loop for interactive querying
