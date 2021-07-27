#! /usr/bin/env python
"""CLI debugger"""

# Python imports
import os
import sys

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


# Reads in "true" network values
def get_true_network_values(filename, variable_name=""):
    """Gets the true network values from a file.

    Args:
        filename (str) : The filename for the true network values.
        variable_name (str, optional) : The variable name in the matlab file.
            Defaults to "".

    Returns:
        true_value_array (ndarry) : A 1D numpy array, of the true network values.
    """

    # Gets the filetype
    filetype = filename.split(".")[-1]

    # Checks the filetype and loads the array
    if filetype == "mat":
        true_value_array = scipy.io.loadmat(filename)[variable_name]
    else:
        logger.critical(f"{filetype} isn't supported right now!")
        raise ValueError

    # Returns the loaded array
    logger.debug(f"array loaded with shape {true_value_array.shape}")
    return true_value_array


# Initialises variables
def init_variables(
    main_function,
    true_value_filename_pres,
    true_value_filename_flow,
    true_variable_name_pres="",
    true_variable_name_flow="",
):
    """Initialises the true and calculated network variables.

    Args:
        main_function (function) : The main function that calculates network pressures etc.
        true_value_filename_pres (str) : The filename for the true network pressure values.
        true_value_filename_flow (str) : The filename for the true network flow values.
        true_variable_name_pres (str, optional) : The pressure variable name in the matlab file.
            Defaults to "".
        true_variable_name_flow (str, optional) : The flow variable name in the matlab file.
            Defaults to "".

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
    ) = main_function()

    # Sets up the network values for the calculated network
    network_vals_calc = network_variables(
        flows,
        pressures,
        time,
        global_nodes,
        vessel_names,
    )

    # Gets the true network values
    true_pres = get_true_network_values(
        true_value_filename_pres, true_variable_name_pres
    )
    true_flow = get_true_network_values(
        true_value_filename_flow, true_variable_name_flow
    )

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
def comparison_plot(
    true_x,
    true_y_pres,
    true_y_flow,
    calc_x,
    calc_y_pres,
    calc_y_flow,
    mode="t",
    show_plot=True,
):
    """Displays a comparison plot of two networks.

    Args:
        true_x (ndarray) : 1D array of the true x axis.
        true_y_pres (ndarray) : 1D array of the true pressure y axis.
        true_y_flow (ndarray) : 1D array of the true flow y axis.
        calc_x (ndarray) : 1D array of the calculated x axis.
        calc_y_pres (ndarray) : 1D array of the calculated pressure y axis.
        calc_y_flow (ndarray) : 1D array of the calculated flow y axis.
        mode (char, optional) : Whether the x-axis represents time or space.
            Options are "t" or "x".
            Solely used to determine x-axis labels.
            Defaults to "t".
        show_plot (bool, optional) : Whether to show the final plot.
            For debugging purposes only.
            Defaults to True.
    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Checks the mode for x axis labelling.
    if mode == "t":
        x_axis_label = "Time (s)"
    elif mode == "x":
        x_axis_label = "Space (cm)"
    else:
        logger.error(f"Unsupported mode {mode}. Removing x-axis labels.")
        x_axis_label = ""

    # Pressures
    plt.subplot(1, 2, 1)
    plt.plot(true_x, true_y_pres, label="True")
    plt.plot(calc_x, calc_y_pres, label="Calculated")
    plt.title("Pressure")
    plt.xlabel(x_axis_label)
    plt.ylabel("Pressure (kPa)")
    plt.legend()

    # Flows
    plt.subplot(1, 2, 2)
    plt.plot(true_x, true_y_flow, label="True")
    plt.plot(calc_x, calc_y_flow, label="Calculated")
    plt.title("Flow")
    plt.xlabel(x_axis_label)
    plt.ylabel("Flow (m/s)")
    plt.legend()

    # Displays plot
    if show_plot:
        plt.show()

    return True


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


# Gets the type of query (time/space etc.)

# Lists vessel names

# Main loop for one shot queries

# Main loop for interactive querying
