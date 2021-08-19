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

    t = np.linspace(0, 10, num=10000)
    pres_ventrical = Heart_Model.generate_myocardium_pressure()

    plt.plot(t, pres_ventrical)
    plt.show()


if __name__ == "__main__":

    logger.debug("Testing heart model...")
    test_generate_myocardium_pressure()
    logger.info("Heart models all passed!")
