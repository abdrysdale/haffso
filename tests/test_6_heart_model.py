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

    plt.plot(t, pres_ventrical)
    plt.show()


if __name__ == "__main__":

    logger.debug("Testing heart model...")
    test_generate_myocardium_pressure()
    logger.info("Heart models all passed!")
