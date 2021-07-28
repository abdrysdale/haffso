#! /usr/bin/end python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import cli_debugger
from src import Main_ADAN56


def test_get_true_network_values():

    # Specifies the filenames for the true vales
    filename_mat = "tests/benchmarking/ADAN56_dx=25mm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"
    area_var_name = "sol_outputa"

    # Gets the true values
    pres = cli_debugger.get_true_network_values(filename_mat, pres_var_name)
    flow = cli_debugger.get_true_network_values(filename_mat, flow_var_name)
    area = cli_debugger.get_true_network_values(filename_mat, area_var_name)


def test_repeat_periodic_axis():

    # Test variables
    periods = 10
    axis_length = 15

    # Tests a flattened array
    axis = np.arange(axis_length)
    new_axis = cli_debugger.repeat_periodic_axis(axis, periods)

    assert new_axis.shape[0] == axis.size * periods
    assert len(new_axis.shape) == 1
    assert np.all(new_axis[: axis.size] == axis)
    assert np.all(new_axis[-axis.size :] == (periods - 1) * (axis[-1] + axis[1]) + axis)

    # Tests an array with a dimensions
    non_flat_axis = np.arange(axis_length)[..., None]
    new_axis = cli_debugger.repeat_periodic_axis(non_flat_axis, periods)

    assert new_axis.shape[0] == axis.size * periods
    assert len(new_axis.shape) == 1
    assert np.all(new_axis[: axis.size] == axis)
    assert np.all(new_axis[-axis.size :] == (periods - 1) * (axis[-1] + axis[1]) + axis)


# Tests the initialisation stage
def test_init_variables():

    # Sets up the main function
    main_function = Main_ADAN56.main

    # Specifies the filenames for the true vales
    filename_mat = "tests/benchmarking/ADAN56_dx=25mm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"
    time_var_name = "t"
    space_var_name = "L"
    nodes_var_name = "gnode"
    elems_var_name = "gelem"

    # Gets the two network objects
    true_network, calc_network = cli_debugger.init_variables(
        main_function,
        filename_mat,
        true_variable_name_pres=pres_var_name,
        true_variable_name_flow=flow_var_name,
        true_variable_name_time=time_var_name,
        true_variable_name_space=space_var_name,
        true_variable_name_nodes=nodes_var_name,
        true_variable_name_elems=elems_var_name,
    )


# Tests the comparison plot
def test_comparison_plot():

    # Sets up initial variables
    x = np.arange(0, 2 * np.pi, 1e-3)
    y1_true = np.sin(x)
    y2_true = np.cos(x)
    y1_calc = np.cos(x)
    y2_calc = np.sin(x)

    return_val = cli_debugger.comparison_plot(
        x,
        y1_true,
        y2_true,
        x,
        y1_calc,
        y2_calc,
        mode=None,
        show_plot=False,
    )

    assert return_val == True


# Tests for metrics
def test_metrics():

    # Gets the metrics
    x = np.zeros(100)
    metrics_output = cli_debugger.metrics(x)

    # Tests mean, mean 1, mean 2, min, max and stdev
    assert metrics_output[0] == 0
    assert metrics_output[1] == 1
    assert metrics_output[2] == 1
    assert metrics_output[3] == 0
    assert metrics_output[4] == 0
    assert metrics_output[5] == 0


# Tests the comparison plot
def test_comparison_metrics():

    # Sets up initial variables
    x = np.arange(0, 2 * np.pi, 1e-3)
    y1_true = np.sin(x)
    y2_true = np.cos(x)
    y1_calc = np.cos(x)
    y2_calc = np.sin(x)

    return_val = cli_debugger.comparison_metrics(
        y1_true,
        y2_true,
        y1_calc,
        y2_calc,
    )

    assert return_val == True


def test_get_array_from_query():

    # Sets up initial variables
    x = np.arange(0, 2 * np.pi, 1e-3)
    x = x.reshape(x.size, 1)
    t = np.arange(0, 4 * np.pi, 1e-3)
    t = t.reshape(1, t.size)

    Q = x * t
    P = (x ** 2) * (t ** 2)

    node_pos = np.random.randint(0, x.size)
    global_nodes = np.array([[0, node_pos], [node_pos + 1, x.size - 1]])
    vessel_names = np.array(["0", "1"])

    # Creates the network variable object
    network_var = cli_debugger.network_variables(
        Q,
        P,
        t,
        x,
        global_nodes,
        vessel_names,
    )

    # Tests vessel 0 at t=0
    vessel_index = 0
    t_pos = 0
    x_pos = None
    return_val = network_var.get_array_from_query(
        vessel_index=vessel_index,
        t_pos=t_pos,
        x_pos=x_pos,
    )
    # Updates variables
    pres_array = network_var.query_pres
    flow_array = network_var.query_flow
    # Performs tests
    assert np.all(pres_array == P[global_nodes[0, 0] : global_nodes[0, 1], 0])
    assert np.all(flow_array == Q[global_nodes[0, 0] : global_nodes[0, 1], 0])
    assert return_val == True

    # Tests vessel 1 at x=0
    vessel_index = 1
    t_pos = None
    x_pos = 0
    return_val = network_var.get_array_from_query(
        vessel_index=vessel_index,
        t_pos=t_pos,
        x_pos=x_pos,
    )
    # Updates variables
    pres_array = network_var.query_pres
    flow_array = network_var.query_flow
    # Performs tests
    assert np.all(pres_array == P[global_nodes[1, 0], :])
    assert np.all(flow_array == Q[global_nodes[1, 0], :])
    assert return_val == True

    # Tests midpoint of whole network
    vessel_index = None
    t_pos = None
    x_pos = None
    return_val = network_var.get_array_from_query(
        vessel_index=vessel_index,
        t_pos=t_pos,
        x_pos=x_pos,
    )
    # Updates variables
    pres_array = network_var.query_pres
    flow_array = network_var.query_flow
    midpoint = int(P.shape[0] / 2)
    # Performs tests
    assert np.all(pres_array == P[midpoint, :])
    assert np.all(flow_array == Q[midpoint, :])
    assert return_val == True


# Tests listing vessel names
def test_list_vessel_names():
    vessels = np.random.rand(50)
    return_value = cli_debugger.list_vessel_names(vessels)
    assert return_value == True


if __name__ == "__main__":

    logger.debug("Testing cli_debugger.py ...")
    test_get_true_network_values()
    test_repeat_periodic_axis()
    test_init_variables()
    test_comparison_plot()
    test_metrics()
    test_comparison_metrics()
    test_get_array_from_query()
    test_list_vessel_names()
    logger.info("cli_debugger.py passed! No need to debug the debugger.")
