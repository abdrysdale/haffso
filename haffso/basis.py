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
        if abs(params[i, 0, 1]) < 1e-6:
            scale = 1 / 2
        else:
            scale = 1
        f_series += scale * params[i, 0, 0] * cos(2 * pi * params[i, 0, 1] * t)
        f_series += params[i, 1, 0] * sin(2 * pi * params[i, 1, 1] * t)
    return f_series


def get_fourier_fit(x, t, num_coefs=4):
    """Gets a Fourier fit to the data.

    Finds a Fourier series fit using a Fourier transform

    Args:
        x (ndarray) : Independent variable where the data is measured.
        t (ndarray) : The dependent data.
        num_coefs (int, optional) : The number of coefficients to fit.
            For each coefficient, finds amplitude and phase for both cosine and sine.
            Thus, num_coefs=N results in 4*N total parameters.

    Returns:
        params (ndarray) : num_coefs fitted Fourier parameters.
    """

    # Gets the Fourier transform and frequency vector
    fft, linspace = _get_fn(
        t,
        np.ndarray,
        (np.fft.fft, np.linspace),
        (torch.fft.fft, torch.linspace),
    )
    x_ft = fft(x) / (len(t) / 2)
    freq = linspace(0, len(t) / t[-1], len(t))

    # Gets the one-sided spectrum
    n_oneside = int(len(t) / 2)
    x_ft_oneside = x_ft[:n_oneside]
    freq_oneside = freq[:n_oneside]

    # Extracts the indexes for frequencies and amplitudes
    re, im, argsort, _abs = _get_fn(
        t,
        np.ndarray,
        (np.real, np.imag, np.argsort, np.abs),
        (torch.real, torch.imag, torch.argsort, torch.abs),
    )
    cos_max_idx = argsort(_abs(re(x_ft_oneside)))[-num_coefs:]
    sin_max_idx = argsort(_abs(im(x_ft_oneside)))[-num_coefs:]

    # Formats for output
    zeros = _get_fn(t, np.ndarray, np.zeros, torch.zeros)
    params = zeros((num_coefs, 2, 2))
    params[:, 0, 0] = _abs(re(x_ft_oneside[cos_max_idx]))  # Cosine amplitudes
    params[:, 0, 1] = freq_oneside[cos_max_idx]  # Cosine frequencies
    params[:, 1, 0] = _abs(im(x_ft_oneside[sin_max_idx]))  # Sine amplitudes
    params[:, 1, 1] = freq_oneside[sin_max_idx]  # Sine frequencies
    return params.flatten()
