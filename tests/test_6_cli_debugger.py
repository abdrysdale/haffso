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
    filename_pres = "tests/benchmarking/matlab_adan56_sol_pres_dx=2.5cm_dt=5ms.mat"
    filename_flow = "tests/benchmarking/matlab_adan56_sol_flow_dx=2.5cm_dt=5ms.mat"
    filename_area = "tests/benchmarking/matlab_adan56_sol_area_dx=2.5cm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"
    area_var_name = "sol_outputa"

    # Gets the true values
    pres = cli_debugger.get_true_network_values(filename_pres, pres_var_name)
    flow = cli_debugger.get_true_network_values(filename_flow, flow_var_name)
    area = cli_debugger.get_true_network_values(filename_area, area_var_name)


# Tests the initialisation stage
def test_init_variables():

    # Sets up the main function
    main_function = Main_ADAN56.main

    # Specifies the filenames for the true vales
    filename_pres = "tests/benchmarking/matlab_adan56_sol_pres_dx=2.5cm_dt=5ms.mat"
    filename_flow = "tests/benchmarking/matlab_adan56_sol_flow_dx=2.5cm_dt=5ms.mat"
    pres_var_name = "sol_outputp"
    flow_var_name = "sol_outputq"

    # Gets the two network objects
    true_network, calc_network = cli_debugger.init_variables(
        main_function,
        filename_pres,
        filename_flow,
        true_variable_name_pres=pres_var_name,
        true_variable_name_flow=flow_var_name,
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


if __name__ == "__main__":

    logger.debug("Testing cli_debugger.py ...")
    test_get_true_network_values()
    test_init_variables()
    test_comparison_plot()
    test_metrics()
    test_comparison_metrics()
    logger.info("cli_debugger.py passed! No need to debug the debugger.")
