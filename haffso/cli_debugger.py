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
from terminaltables import AsciiTable

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from scripts import ADAN56


# Class for the network object.
class network_variables:
    """Class to store the network variables

    Args:
        Q (ndarray) : The calculated flows accross the network.
        P (ndarray) : The calculated pressures accross the network.
        t (ndarray) : The time axis for the network.
        x (ndarray) : The space axis for the network.
        global_nodes (ndarray) : The global start and end nodes for each vessel.
        vessel_names (ndarray) : The names of the vessels.

    Attributes:
        Q (ndarray) : The calculated flows accross the network.
        P (ndarray) : The calculated pressures accross the network.
        t (ndarray) : The time axis for the network.
        x (ndarray) : The space axis for the network.
        global_nodes (ndarray) : The global start and end nodes for each vessel.
        vessel_names (ndarray) : The names of the vessels.
        query_axis (ndarray) : The resulting axis from a given query.
        query_pres (ndarray) : The resulting presure array from a given query.
        query_flow (ndarray) : The resulting flow array from a given query.

    """

    def __init__(self, Q, P, t, x, global_nodes, vessel_names):
        # Assigns the variables to internal properties
        self.Q = Q
        self.P = P
        self.t = t
        self.x = x
        self.global_nodes = global_nodes
        self.vessel_names = vessel_names

        logger.debug(
            "Object intialised with the following variable shapes:\n"
            f"Q:\t\t{Q.shape}\n"
            f"P:\t\t{P.shape}\n"
            f"t:\t\t{t.shape}\n"
            f"x:\t\t{x.shape}\n"
            f"global_nodes:\t{global_nodes.shape}\n"
        )

    # Returns the pressure and flow arrays from the type of query
    def get_array_from_query(self, vessel_index=None, t_pos=None, x_pos=None):
        """Returns the pressure and flow arrays from the type of query.

        Args:
            vessel_index (int, optional) : The vessel index for the queried vessel.
                Defaults to None.
                If None, then passes the whole network.
            t_pos (int, optional) : The position in time to query.
                Defaults to None.
                If None, then passes the whole time array.
            x_pos (int, optional) : The position in space to query.
                Defaults to None.
                If None and t_pos is None, the passes the whole vessel/network.
                If None and t_pos is not None, then passes the midpoint of the vessel/network.
                If both t_pos and x_pos are not None, then space is assumed.

        Returns:
            return value (bool) : True if sucessful, False otherwise.
        """

        # Assigns internal variables
        global_nodes = self.global_nodes

        # Restricts space to a single vessel (or whole network)
        if vessel_index == None:
            vessel_pres = self.P
            vessel_flow = self.Q
            axis = self.x
        else:
            vessel_pres = self.P[
                global_nodes[vessel_index, 0] : global_nodes[vessel_index, 1], :
            ]
            vessel_flow = self.Q[
                global_nodes[vessel_index, 0] : global_nodes[vessel_index, 1], :
            ]
            axis = self.x[global_nodes[vessel_index, 0] : global_nodes[vessel_index, 1]]
        # Checks if query fixed time or fixed space
        if t_pos != None:
            vessel_pres = vessel_pres[:, t_pos]
            vessel_flow = vessel_flow[:, t_pos]
        elif x_pos != None:
            vessel_pres = vessel_pres[x_pos, :]
            vessel_flow = vessel_flow[x_pos, :]
            axis = self.t
        else:
            midpoint = int(vessel_pres.shape[0] / 2)
            vessel_pres = vessel_pres[midpoint, :]
            vessel_flow = vessel_flow[midpoint, :]
            axis = self.t

        # Sets up internal variables
        self.query_axis = axis
        self.query_pres = vessel_pres
        self.query_flow = vessel_flow

        logger.debug(
            "Internal variables updated with the following shapes:\n"
            f"axis:\t{axis.shape}\n"
            f"pres:\t{vessel_pres.shape}\n"
            f"flow:\t{vessel_flow.shape}\n"
        )

        return True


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

    # Flattens time axis for 3D arrays
    if len(true_value_array.shape) == 3:
        true_value_array = true_value_array.reshape(
            true_value_array.shape[0],
            true_value_array.shape[1] * true_value_array.shape[2],
            order="F",
        )

    # Returns the loaded array
    logger.debug(f"array loaded with shape {true_value_array.shape}")
    return true_value_array


# Repeats periodics axis
def repeat_periodic_axis(axis, periods, final_step=None):
    """Repeats an axis over a number of periods

    Say a time axis is used to represent a single heart beat.
    This function would extend that time axis to be used over multiple heart beats.

    Args:
        axis (ndarray) : A periodic axis.
        periods (int) : The number of periods to repeat the axis for.
        final_step (float, optional) : The step size between the last element of period N and the first element of period N + 1.
            If None, calculates this step size as the difference between 1st and 2nd element.
            Defaults to None.

    Returns:
        new_axis (ndarray) : The axis repeated over a number of periods.

    """

    # Flattens the axis
    axis = axis.flatten()

    # Gets step size
    if final_step == None:
        final_step = axis[1] - axis[0]

    # Gets repeated axis
    new_axis = np.zeros((axis.size, periods))  # Initialises axis
    new_axis += axis[:, None]  # Copies the original axis into each row
    new_axis += np.arange(periods)[None, :] * axis[-1]  # Makes each row a period apart
    new_axis += np.arange(periods)[None, :] * final_step  # Adds the final_step size

    return new_axis.flatten("F")  # Flattens and returns the result


# Initialises variables
def init_variables(
    main_function,
    true_value_filename,
    true_variable_name_pres="",
    true_variable_name_flow="",
    true_variable_name_time="",
    true_variable_name_space="",
    true_variable_name_elems="",
    true_variable_name_nodes="",
):
    """Initialises the true and calculated network variables.

    Args:
        main_function (function) : The main function that calculates network pressures etc.
        true_value_filename (str) : The filename for the true network values.
        true_variable_name_pres (str, optional) : The pressure variable name in the matlab file.
            Defaults to "".
        true_variable_name_flow (str, optional) : The flow variable name in the matlab file.
            Defaults to "".
        true_variable_name_time (str, optional) : The time variable name in the matlab file.
            Defaults to "".
        true_variable_name_space (str, optional) : The space variable name in the matlab file.
            Defaults to "".
        true_variable_name_elems (str, optional) : The element variable name in the matlab file.
            Defaults to "".
        true_variable_name_nodes (str, optional) : The nodes variable name in the matlab file.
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
        global_elems,
        vessel_names,
        pwv,
    ) = main_function()

    # Sets up the network values for the calculated network
    network_vals_calc = network_variables(
        flows,
        pressures,
        time,
        np.arange(flows.shape[0]),
        global_nodes,
        vessel_names,
    )

    # Gets the true network values
    true_pres = get_true_network_values(true_value_filename, true_variable_name_pres)
    true_flow = get_true_network_values(true_value_filename, true_variable_name_flow)
    true_time = get_true_network_values(true_value_filename, true_variable_name_time)
    true_space = get_true_network_values(true_value_filename, true_variable_name_space)
    true_nodes = get_true_network_values(true_value_filename, true_variable_name_nodes)
    true_elems = get_true_network_values(true_value_filename, true_variable_name_elems)

    # Performs fixes to values and axis
    true_pres /= 1e4  # Convert from Ba to kPa
    true_time = repeat_periodic_axis(
        true_time, int(true_pres.shape[1] / true_time.size), final_step=0
    )

    # Sets up the network values for the true network
    # TODO: Don't assume a shared time axis and global_nodes
    network_vals_true = network_variables(
        true_flow,
        true_pres,
        true_time,
        true_space,
        true_nodes,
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
    title="",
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
        title (str, optional) : Title of the plot.
            Defaults to "".
        show_plot (bool, optional) : Whether to show the final plot.
            For debugging purposes only.
            Defaults to True.
    Returns:
        return value (bool) : True if successful, False otherwise.
    """

    # Checks the mode for x axis labelling.
    # TODO: Fix x axis
    if mode == "t":
        x_axis_label = "Time (s)"
    elif mode == "x":
        x_axis_label = "Space (cm)"
        true_x = np.arange(true_y_flow.size)
        calc_x = np.arange(calc_y_flow.size)
    else:
        logger.error(f"Unsupported mode {mode}. Removing x-axis labels.")
        x_axis_label = ""

    # Pressures
    plt.subplot(1, 2, 1)
    plt.plot(true_x[: true_y_pres.size], true_y_pres, label="True")
    plt.plot(calc_x[: calc_y_pres.size], calc_y_pres, label="Calculated")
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
        np.std(x),
        x.shape,
        x.dtype,
    )


# Displays some comparison metrics for the two networks.
def comparison_metrics(
    true_array_pres,
    true_array_flow,
    calc_array_pres,
    calc_array_flow,
):
    """
    Args:
        true_array_pres (ndarray) : The 1D array of true pressure values.
        true_array_flow (ndarray) : The 1D array of true flow values.
        calc_array_pres (ndarray) : The 1D array of calculated pressure values.
        calc_array_flow (ndarray) : The 1D array of calculated flow values.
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
    ) = metrics(true_array_pres)

    # True flow
    (
        flow_mean_true,
        flow_lw_mean_true,
        flow_sw_mean_true,
        flow_min_true,
        flow_max_true,
        flow_stdev_true,
        flow_shape_true,
        flow_dtype_true,
    ) = metrics(true_array_flow)

    # Calculated pressure
    (
        pres_mean_calc,
        pres_lw_mean_calc,
        pres_sw_mean_calc,
        pres_min_calc,
        pres_max_calc,
        pres_stdev_calc,
        pres_shape_calc,
        pres_dtype_calc,
    ) = metrics(calc_array_pres)

    # Calculated flow
    (
        flow_mean_calc,
        flow_lw_mean_calc,
        flow_sw_mean_calc,
        flow_min_calc,
        flow_max_calc,
        flow_stdev_calc,
        flow_shape_calc,
        flow_dtype_calc,
    ) = metrics(calc_array_flow)

    # Creates the table list
    pres_table_data = [
        ["Metric", "True", "Calculated"],
        ["Mean", pres_mean_true, pres_mean_calc],
        ["LW Mean", pres_lw_mean_true, pres_lw_mean_calc],
        ["SW Mean", pres_sw_mean_true, pres_sw_mean_calc],
        ["Min", pres_min_true, pres_min_calc],
        ["Max", pres_max_true, pres_max_calc],
        ["Stdev", pres_stdev_true, pres_stdev_calc],
        ["Shape", pres_shape_true, pres_shape_calc],
        ["Dtype", pres_dtype_true, pres_dtype_calc],
    ]
    flow_table_data = [
        ["Metric", "True", "Calculated"],
        ["Mean", flow_mean_true, flow_mean_calc],
        ["LW Mean", flow_lw_mean_true, flow_lw_mean_calc],
        ["SW Mean", flow_sw_mean_true, flow_sw_mean_calc],
        ["Min", flow_min_true, flow_min_calc],
        ["Max", flow_max_true, flow_max_calc],
        ["Stdev", flow_stdev_true, flow_stdev_calc],
        ["Shape", flow_shape_true, flow_shape_calc],
        ["Dtype", flow_dtype_true, flow_dtype_calc],
    ]

    # Sets up the table object
    pres_table = AsciiTable(pres_table_data, "Pressure (kPa)")
    flow_table = AsciiTable(flow_table_data, "Flow (m/s)")

    # Prints the table to the screen
    print(pres_table.table)
    print()
    print(flow_table.table)
    print()

    return True


# Lists vessel names
def list_vessel_names(vessel_names):
    """Lists the vessel names

    Args:
        vessel_indexes (tuple) : A list of the vessel indexes.
        vessel_names (tuple) : A list of the vessel names.

    Returns:
        return value (bool) : True if sucessful, False otherwise.
    """

    # Sets up list for table
    title = "Vessels"
    vessel_table = [["Index", "Name"]]
    for i in range(len(vessel_names)):
        vessel_table.append([i, vessel_names[i]])

    # Displays result
    table = AsciiTable(vessel_table, title)
    print(table.table)
    print()

    return True


# Main loop for interactive querying
def main():
    """Main loop for interactive querying

    Returns:
        return value (bool) : True if successful, False otherwise.

    """

    # Sets use of graphical backend for matplotlib
    matplotlib.use("TKAgg")

    # Sets up the main function
    main_function = ADAN56.main

    # Specifies the filenames for the true vales
    filename_mat = "tests/benchmarking/ADAN56_dx=25mm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"
    time_var_name = "t"
    space_var_name = "L"
    nodes_var_name = "gnode"
    elems_var_name = "gelem"

    # Gets the two network objects
    # TODO: Handle this function in a better manner.
    # TODO: Export matlab file into hdf5 or csv
    true_network, calc_network = init_variables(
        main_function,
        filename_mat,
        true_variable_name_pres=pres_var_name,
        true_variable_name_flow=flow_var_name,
        true_variable_name_time=time_var_name,
        true_variable_name_space=space_var_name,
        true_variable_name_nodes=nodes_var_name,
        true_variable_name_elems=elems_var_name,
    )

    # List of possible queries
    queries = ["t", "x", "v", "i", "p", "m", "q"]

    # Sets initial variables
    t_pos = None
    x_pos = None
    vessel_index = None
    mode = "t"
    true_network.get_array_from_query(
        vessel_index=vessel_index, t_pos=t_pos, x_pos=x_pos
    )
    calc_network.get_array_from_query(
        vessel_index=vessel_index, t_pos=t_pos, x_pos=x_pos
    )

    # TODO: Handle query in more elegant way.
    # TODO: Add a help function.
    # TODO: Handle assigning None type in a more elagent way.
    # TODO: Check bounds for t_pos, x_pos and vessel_index.
    while True:
        logger.info(f"v={vessel_index}, t={t_pos}, x={x_pos}, mode={mode}")
        query = input("Enter your query: ")

        if query == "t":
            t_pos = int(input("Enter time position: "))
            x_pos = None
            mode = "x"
            if t_pos < 0:
                t_pos = None
                mode = "t"
        elif query == "x":
            x_pos = int(input("Enter spacial position: "))
            t_pos = None
            mode = "t"
            if x_pos < 0:
                x_pos = None
        elif query == "v":
            vessel_index = int(input("Enter vessel index: "))
            if vessel_index < 0:
                vessel_index = None
        elif query == "i":
            list_vessel_names(true_network.vessel_names)
        elif query == "p":
            comparison_plot(
                true_network.query_axis,
                true_network.query_pres,
                true_network.query_flow,
                calc_network.query_axis,
                calc_network.query_pres,
                calc_network.query_flow,
                mode=mode,
            )
        elif query == "m":
            comparison_metrics(
                true_network.query_pres,
                true_network.query_flow,
                calc_network.query_pres,
                calc_network.query_flow,
                mode=mode,
            )
        elif query == "q":
            break
        else:
            logger.error(
                f"Query {query} not understood.\n" f"Queries must be {queries}."
            )

        if query == "t" or query == "x" or query == "v":
            true_network.get_array_from_query(
                vessel_index=vessel_index,
                t_pos=t_pos,
                x_pos=x_pos,
            )
            calc_network.get_array_from_query(
                vessel_index=vessel_index,
                t_pos=t_pos,
                x_pos=x_pos,
            )

    return True


if __name__ == "__main__":
    main()
