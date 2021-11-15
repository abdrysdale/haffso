""" A module containing heart model functions """

#! /usr/bin/env py

# Module imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import skimage.filters
from loguru import logger

matplotlib.use("TKAgg")


def fourier_series(x, a, b, w):
    """Generates a Fourier Series

    Arg:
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


if __name__ == "__main__":

    x = np.arange(0, 1, 0.001)
    a = [111.7, 91.26, -90.82, -69.79, -49.8, -45.65]
    b = [189.9, 116.3, 0.1217, 21, -23.42]
    w = 6.396
    y = fourier_series(x, a, b, w)
    plt.plot(x, y)
    plt.show()
