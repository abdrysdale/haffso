"""Sample basis functions"""
#! /usr/bin/env python

# Module imports
import numpy as np
import torch
from loguru import logger
import scipy.optimize


def _check_fs_coef(coef):
    """Checks the formatting of the Fourier series coefficients"""
    if len(coef) % 4 != 0:
        logger.error(
            f"Expected the number of coefficients to be divisible by 4 but got {len(coef)}."
            "Expects the format to be amplitude and frequency pairs alternating"
            "between cosine and sine components in a flattened tensor.\n"
            "That is:\n[a_0, f_a0, b_0, f_b0, ..., a_N, f_aN, b_N, f_bN]\n"
            "Where the subscript a and b are used to denote cosine and sine components"
            " respectively. With f representing the associated frequency"
        )
        raise ValueError("Length of coefficients cannot be odd")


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


def _format_input(args, t, shape=(-1, 2, 2)):
    """Formats the input arguments accordingly"""
    if isinstance(t, np.ndarray):
        return np.array(args).reshape(shape)
    elif isinstance(t, torch.Tensor):
        return torch.tensor(args).view(shape)
    else:
        logger.error(
            f"Expected t to be of type {np.ndarray} or {torch.Tensor} but got {type(t)}."
        )
        raise NotImplementedError("Only torch tensors or numpy arrays are supported")


def fourier(args, t):
    """Returns a Fourier series evaluated at t for the given coefficients

    Args:
        args (tuple) : Fourier series angular frequency and coefficients.
            Expects the format to be:
            [a_0, f_a0, b_0, f_b0, ..., a_N, f_aN, b_N, f_bN]
            With an even number of sine and cosine parts.
        t (ndarray or torch tensor) : Time axis to evaluate the Fourier series.

    Returns:
        f_series (ndarray or tensor) : Fourier series evaluated along t.
    """

    # Checks coefficients
    _check_fs_coef(args)
    params = _format_input(args, t, shape=(-1, 2, 2))

    sin, cos, zeros, pi = _get_fn(
        t,
        np.ndarray,
        (np.sin, np.cos, np.zeros, np.pi),
        (torch.sin, torch.cos, torch.zeros, torch.pi),
    )

    f_series = zeros(len(t))
    for i in range(params.shape[0]):
        f_series += params[i, 0, 0] * cos(2 * pi * params[i, 0, 1] * t)
        f_series += params[i, 1, 0] * sin(2 * pi * params[i, 1, 1] * t)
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

    param_init = np.ones(num_coefs)
    coefs, _ = scipy.optimize.curve_fit(func, xdata, ydata, p0=param_init, **kwargs)
    return coefs
