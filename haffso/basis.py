"""Sample basis functions"""
#! /usr/bin/env python

# Module imports
import numpy as np
import torch
from loguru import logger
import scipy.optimize


def _check_fs_coef(coef):
    """Checks the formatting of the Fourier series coefficients"""
    if len(coef) % 2 != 0:
        logger.error(
            f"Expected the number of coefficients to be even but got {len(coef)}."
            "Expects the format to be: (angular_frequency, a_0, a_1, b_1, ..., a_N, b_N)."
        )
        raise ValueError("Length of coefficients cannot be odd")
    if len(coef) < 4:
        logger.error(
            "A Fourier series needs at least angular frequency, a_0, a_1 and b_1 "
            f"coefficients. Only {len(coef)} were provided."
        )
        raise ValueError("Length of coefficients must be greater than 3")


def _get_fn(var, default_type, default_fn, fallback_fn):
    """Returns a default function if var is of default type, else returns a fallback function

    Args:
        var (object) : Object to determine the function type.
        default_type (type) : If var is an instance of default_type will return default_fn.
            Else, returns the fallback_fn
        default_fn (function) : Function to return if var is an instance of default_type.
        fallback_fn (function) : Function to return if var is not an instance of default_type.
    """
    if isinstance(var, default_type):
        return default_fn
    return fallback_fn


def _get_sine_fn(var):
    """Returns the correct sine function for the variable

    Returns:
        sine_fn (function) :  np.sin if var is an ndarray, else torch.sin
    """
    return _get_fn(var, np.ndarray, np.sin, torch.sin)


def _get_cosine_fn(var):
    """Returns the correct sine function for the variable

    Returns:
        sine_fn (function) :  np.sin if var is an ndarray, else torch.sin
    """
    return _get_fn(var, np.ndarray, np.cos, torch.cos)


def fourier(args, t):
    """Returns a Fourier series evaluated at t for the given coefficients

    Args:
        args (tuple) : Fourier series angular frequency and coefficients.
            Expects the format to be: (angular_frequency, a_0, a_1, b_1, ..., a_N, b_N).
            Hence, coef must be even.
        t (ndarry or torch tensor) : Time axis to evaluate the Fourier series.

    Returns:
        f_series (ndarray or tensor) : Fourier series evaluated along t.
    """

    # Checks coefficients
    _check_fs_coef(args)

    # Gets sine and cosine functions
    sin, cos = _get_sine_fn(t), _get_cosine_fn(t)

    # Gets the angular frequency and initial amplitude
    ang_freq = args[0]
    a0 = args[1]
    coef_list = args[2:]

    zeros = _get_fn(t, np.ndarray, np.zeros, torch.zeros)
    f_series = zeros(t.shape)

    n = 0
    f_series += a0 / 2
    for i, coef in enumerate(coef_list):
        if i % 2 == 0:
            fn = cos
            n += 1
        else:
            fn = sin
        f_series += coef * fn(ang_freq * n * t)

    return f_series


def fourier_fit_wrapper(xdata, *args):
    """A wrapper for the Fourier function"""
    return fourier([*args], xdata)


def get_fourier_fit(xdata, ydata, num_coefs=10, func=fourier_fit_wrapper, **kwargs):
    """Gets a Fourier fit to the data.

    Finds a Fourier series fit to the first order harmonics.
    **kwargs are passed directly to scipy.optimize.curve_fit

    Args:
        xdata (ndarray) : Independent variable where the data is measured.
        ydata (ndarray) : The dependent data.
        num_coefs (int, optional) : The number of Fourier coefficients to fit.
            Naturally fits the first (num_coefs - 1) / 2 harmonics.
            Defaults to 10.
        func (funciton) : The Fourier function to use.
            Defaults to haffso.basis.fourier_fit_wrapper

    Returns:
        coefs (ndarray) : num_coefs fitted Fourier coefficients.
    """

    param_init = np.zeros(num_coefs)
    coefs, _ = scipy.optimize.curve_fit(func, xdata, ydata, p0=param_init, **kwargs)
    return coefs
