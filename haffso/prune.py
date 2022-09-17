"""Functions for pruning signals"""

# Module imports
import numpy as np
import scipy.ndimage


def check_periodic(signal, tol=0.1):
    """Checks if a signal is periodic

    Args:
        signal (ndarray) : A 1D signal.
        tol (float, optional) : Absolute tolerance between the first and last values.
            Defaults to 0.1

    Returns:
        return_val (bool) : True if the signal is periodic, False otherwise.
    """
    return np.abs(signal[0] - signal[-1]) < tol


def check_turning_points(signal, tol=1e-3, sigma=2, max_turning_points=5):
    """Checks if a signal doesn't have too many turning points

    Args:
        signal (ndarray) : A 1D signal.
        tol (float, optional) : Relative tolerance of each turning point.
            Defaults to 1e-3.
        sigma (float, optional) : Gaussian smoothing kernel size for the smoothing
            the signal derivates. Defaults to 2.
        max_turning_points (int, optional) : Maximum number of turning points.
            Defaults to 5.

    Returns:
        return_val (bool) : True if the signal has less than max_turning_points turning points.
    """
    tp = np.abs(np.diff(scipy.ndimage.gaussian_filter(signal, sigma))) < tol
    return np.sum(tp[1:] > tp[:-1]) < max_turning_points
