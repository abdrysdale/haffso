# Python imports
import os
import sys

# Module imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from loguru import logger

matplotlib.use("TKAgg")

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Heart_Model


def test_smooth_disconuities():

    # Sets initial parameters
    array = np.zeros(100)
    array[50] = 1

    # Smooths
    smoothed_array = Heart_Model.smooth_disconuities(
        array,
        disconuity_value=0.5,
        smoothing_range=20,
        sigma=2.5,
    )

    # Checks key values
    assert smoothed_array[50] < 0.2
    assert smoothed_array[0] == 0
    assert smoothed_array[-1] == 0
    assert np.mean(smoothed_array) < 0.01


def test_generate_myocardium_pressure():

    # Sets up initial variables
    time_steps_per_beat = 1000
    no_cycles = 2
    pres_peak = 15e4
    pres_end_diastole = 1e4
    time_const_contract = 2e-2
    time_const_relax = 2e-2
    bpm = 60
    ejection_time = 2e-1
    ejection_start_tol = 1e-2

    # Creates the time axis
    t = np.linspace(
        0,
        no_cycles * 60 / bpm,
        num=no_cycles * time_steps_per_beat,
    )

    pres_ventrical = Heart_Model.generate_myocardium_pressure(
        time_steps_per_beat=time_steps_per_beat,
        no_cycles=no_cycles,
        pres_peak=pres_peak,
        time_const_contract=time_const_contract,
        time_const_relax=time_const_relax,
        bpm=bpm,
        ejection_time=ejection_time,
        ejection_start_tol=ejection_start_tol,
    )

    # Test parameters
    tol = 1e-3

    # Start and end values should be similar to end diastole pressure
    assert np.abs((pres_ventrical[0] - pres_end_diastole) / pres_end_diastole) < tol
    assert (
        np.abs((pres_ventrical[-1] - pres_end_diastole) / pres_end_diastole) < 20 * tol
    )

    # Max value should be peak pressure (within a tolerance)
    assert np.abs((pres_peak - np.max(pres_ventrical)) / pres_peak) < tol

    # Fraction of pressure spent near peak value should be similar to
    # fractional ejection time
    ejection_tol = 4e-2
    calc_ejection_time = (
        np.sum(
            np.abs((pres_ventrical - np.max(pres_ventrical)) / np.max(pres_ventrical))
            < ejection_tol
        )
        / pres_ventrical.size
    )
    true_ejection_time = ejection_time / (60 / bpm)
    assert (
        np.abs((calc_ejection_time - true_ejection_time) / true_ejection_time)
        < ejection_tol
    )


if __name__ == "__main__":

    logger.debug("Testing heart model...")
    test_smooth_disconuities()
    test_generate_myocardium_pressure()
    logger.info("Heart models all passed!")
