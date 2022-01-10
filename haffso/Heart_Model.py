""" A module containing heart model functions """

#! /usr/bin/env py

# Module imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import skimage.filters
from loguru import logger


def fourier_series(x, a, b, w):
    """Generates a Fourier Series

    Args:
        x (ndarray) : A 1D numpy array.
        a (list) : A list of the cosine coefficients from a0 to aN.
        b (list) : A list of the sine coefficients from b1 to bN.
        w (float) : Angular frequency.

    Returns:
        y (ndarray) : The Fourier series evaluated at x.
    """

    # Initialises output array
    y = np.zeros(x.size)

    # Adds the other coefficients
    for i in range(len(a)):

        if i == 0:
            y += a[0]
        else:
            y += a[i] * np.cos(i * x * w) + b[i - 1] * np.sin(i * x * w)

    return y


def gen_inflow(a, b, w, heart_rate):
    """Generates a Fourier series inflow from heart rate

    Args:
        a (list) : A list of the cosine coefficients from a0 to aN.
        b (list) : A list of the sine coefficients from b1 to bN.
        w (float) : Angular frequency.
        heart_rate (float) : Heart rate in beats per minute.

    Returns:
        q_in (ndarray) : Inflow over one cardiac cycle.
        t (ndarray) : Time axis for the inflow parameter.
    """

    x = np.arange(0, 1, 0.001)
    q_in = fourier_series(x, a, b, w)

    t = x * (60 / heart_rate)

    return q_in, t


if __name__ == "__main__":

    matplotlib.use("TKAgg")

    x = np.arange(0, 1, 0.001)
    a = [111.7, 91.26, -90.82, -69.79, -49.8, -45.65]
    b = [189.9, 116.3, 0.1217, 21, -23.42]
    w = 6.396
    y = fourier_series(x, a, b, w)
    plt.plot(x, y)
    plt.show()
