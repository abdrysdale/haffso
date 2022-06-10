""" A module containing heart model functions """

#! /usr/bin/env py

# Python imports
import os
import sys

# Module imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import skimage.filters
from loguru import logger

# Local imports
BASE_DIR = os.path.dirname(os.getcwd())
sys.path.append(BASE_DIR)
import haffso


def heart_fit(data, t, num_pulse_coefs=10, num_notch_coefs=4, tol=1e-2):
    """Fits coefficients to a heart signal

    Args:
        data (ndarray) : 1D transient signal.
        t (ndarray) : Time axis.
        num_pulse_coefs (int, optional) : Number of Fourier series coefficients to fit to the
            signal pulse.
            Defaults to 10.
        num_notch_coefs (int, optional) : Number of Fourier series coefficients to fit to the
            signal notch.
            Defaults to 4.
        tol (float, optional) : Signal values bellow this magnitude are assumed to be zero.

    Returns:
        fit (dict) : A dictionary consisting of:
            {
                "delay" : delay_before_start_of_pulse,
                "pulse" : [pulse_duration, pulse_fitted_fourier_coefficients],
                "notch" : [notch_duration, notch_fitted_fourier_coefficients],
            }

    """
    # Delay
    delay_end = np.argmax(np.abs(data) >= tol)
    delay_dur = t[delay_end]

    # Pulse
    pulse_end = delay_end + np.argmax(data[delay_end:] <= tol)
    pulse_dur = t[pulse_end] - t[delay_end]
    pulse_coefs = haffso.basis.get_fourier_fit(
        data[delay_end:pulse_end], max_coefs=num_pulse_coefs
    )

    # Notch
    notch_end = data.size - np.argmax(np.flip(np.abs(data)) >= tol)
    notch_dur = t[notch_end] - t[pulse_end]
    notch_coefs = haffso.basis.get_fourier_fit(
        -data[pulse_end:notch_end],
        max_coefs=num_notch_coefs,
    )

    fit = {
        "delay": delay_dur,
        "pulse": [pulse_dur, pulse_coefs],
        "notch": [notch_dur, notch_coefs],
    }
    return fit


def heart_signal_from_fit(fit_dict, t, sigma=0):

    # Unpacks fit coefficients and gets end points of each section
    delay_dur = fit_dict["delay"]
    [pulse_dur, pulse_coefs] = fit_dict["pulse"]
    [notch_dur, notch_coefs] = fit_dict["notch"]

    delay_end = np.argmin(np.abs(t - delay_dur))
    pulse_end = np.argmin(np.abs(t - (delay_dur + pulse_dur)))
    notch_end = np.argmin(np.abs(t - (delay_dur + pulse_dur + notch_dur)))

    if notch_end - pulse_end < len(notch_coefs):
        notch_end = pulse_end + len(notch_coefs)

    # Intialises the signal
    signal = np.zeros(t.size)

    # Adds the pulse
    signal[delay_end:pulse_end] = haffso.basis.fourier(
        pulse_coefs, t[delay_end:pulse_end]
    )

    # Smooths the pulse decline
    pulse_peak = np.argmax(signal[delay_end:pulse_end])
    signal[pulse_peak:pulse_end] = scipy.ndimage.gaussian_filter(
        signal[pulse_peak:pulse_end],
        sigma=sigma,
    )

    # Adds the notch
    signal[pulse_end:notch_end] = -haffso.basis.fourier(
        notch_coefs, t[pulse_end:notch_end]
    )

    return signal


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
