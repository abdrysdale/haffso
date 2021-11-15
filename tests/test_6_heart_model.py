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


def test_fourier_series():

    # Defines testing variables
    x = np.arange(0, np.pi, 0.001)

    # Constant output
    a_coeff = [1]
    b_coeff = [0]
    omega = 1
    output = Heart_Model.fourier_series(x, a_coeff, b_coeff, omega)
    assert np.all(output == a_coeff)

    # Cosine output
    a_coeff = [0, 1]
    b_coeff = [0]
    omega = 2
    output = Heart_Model.fourier_series(x, a_coeff, b_coeff, omega)
    assert np.all(output == np.cos(x * omega))

    # Sine output
    a_coeff = [0, 0]
    b_coeff = [1]
    omega = 3
    output = Heart_Model.fourier_series(x, a_coeff, b_coeff, omega)
    assert np.all(output == np.sin(x * omega))


if __name__ == "__main__":

    logger.debug("Testing heart model...")
    test_fourier_series()
    logger.info("Heart models all passed!")
