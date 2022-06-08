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


def get_fourier_fit(signal, max_coefs=16):
    """Gets a Fourier fit to a signal

    Args:
        signal (ndarray or tensor) : A 1D transient signal.
        max_coefs (int) : Maximum number of coefficients to extract.
            If N, extracts N/2 real values and N/2 imaginary values.
            Defaults to 16.

    Returns:
        fourier_fit (ndarray or tensor) : The first max_coef coefficients of the Fourier
            transform. The array/tensor is constructed as [*real_values, *imaginary_values].
    """
    # Gets appropriate functions
    fft, cat, real, imag = _get_fn(
        signal,
        torch.Tensor,
        (torch.fft.fft, torch.cat, torch.real, torch.imag),
        (np.fft.fft, np.concatenate, np.real, np.imag),
    )
    ft_coef = fft(signal)[: max_coefs // 2]
    return cat((real(ft_coef), imag(ft_coef)))


def fourier(ft_coefs, t):
    """Gets an inverse Fourier transform from Fourier transform coefficients

    Args:
        ft_coefs (ndarray or tensor) : The first Fourier transform amplitudes in the format
            [*real_values or *imaginary_values].
        t (ndarray or tensor) : Time axis for the Fourier transformation
            - just used for type and size.

    Returns:
        ift (ndarray or tensor) : Inverse Fourier transformation of the Fourier transformation
            reconstructed from ft_coefs and t.
    """
    # Gets correct functions
    zeros, _complex, cat, real, imag, flip, dim, _abs, ifft = _get_fn(
        t,
        torch.Tensor,
        (
            torch.zeros,
            torch.cfloat,
            torch.cat,
            torch.real,
            torch.imag,
            torch.flip,
            {"dims": [0]},
            torch.abs,
            torch.fft.ifft,
        ),
        (
            np.zeros,
            "complex128",
            np.concatenate,
            np.real,
            np.imag,
            np.flip,
            {"axis": [0]},
            np.abs,
            np.fft.ifft,
        ),
    )

    # Converts ft_coefs to the correct format - done outside of _get_fn() for clarity
    if isinstance(t, torch.Tensor) and not isinstance(ft_coefs, torch.Tensor):
        ft_coefs = torch.tensor(ft_coefs)
    elif isinstance(t, np.ndarray) and not isinstance(ft_coefs, np.ndarray):
        ft_coefs = np.array(ft_coefs)

    # Gets one sided values
    num_os = len(t.flatten()) // 2
    num_coefs_os = len(ft_coefs.flatten()) // 2
    ft_os = zeros(num_os, dtype=_complex)
    ft_os[:num_coefs_os] += ft_coefs[:num_coefs_os]  # Real
    ft_os[:num_coefs_os] += ft_coefs[num_coefs_os:] * 1j  # Complex

    # Constructs two sided values
    ft_size = len(t.flatten())
    ft = zeros(ft_size, dtype=_complex)
    if (ft_size) % 2 == 1:
        pad = zeros(2, dtype=_complex)
    else:
        pad = zeros(1, dtype=_complex)
    ft += cat((real(ft_os), pad, flip(real(ft_os)[1:], **dim)))
    ft += cat((imag(ft_os), pad, -flip(imag(ft_os)[1:], **dim))) * 1j

    return _abs(ifft(ft))  # Should be real but enforcing this directly
