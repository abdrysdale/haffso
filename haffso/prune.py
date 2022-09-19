"""Functions for pruning signals"""

# Local imports
import os
import sys
import shutil

# Module imports
import numpy as np
import scipy.ndimage
from tqdm import tqdm
import toml

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import VPD


def check_periodic(signal, tol=0.1, axis=0):
    """Checks if a signal is periodic

    Args:
        signal (ndarray) : A 1D signal or a matrix of 1D signals.
        tol (float, optional) : Absolute tolerance between the first and last values.
            Defaults to 0.1
        axis (int, optional) : If 0, takes each row of the 2D array to be a signal.
            Else, takes each column of the 2D array to be a signal.
            Defaults to 0.

    Returns:
        return_val (bool) : True if the signal is periodic, False otherwise.
    """
    if len(signal.shape) == 1:
        return np.abs(signal[0] - signal[-1]) < tol
    elif len(signal.shape) == 2:
        if axis == 0:
            return np.all(np.abs(signal[:, 0] - signal[:, -1]) < tol)
        elif axis == 1:
            return np.all(np.abs(signal[0, :] - signal[-1, :]) < tol)
        else:
            raise NotImplementedError(f"Axis {axis} is not supported")
    else:
        raise NotImplementedError(f"{len(signal.shape)}D arrays are not supported")


def check_turning_points(signal, tol=1e-3, sigma=2, max_turning_points=5, axis=0):
    """Checks if a signal doesn't have too many turning points

    Args:
        signal (ndarray) : A 1D signal or a matrix of 1D signals.
        tol (float, optional) : Relative tolerance of each turning point.
            Defaults to 1e-3.
        sigma (float, optional) : Gaussian smoothing kernel size for the smoothing
            the signal derivates. Defaults to 2.
        max_turning_points (int, optional) : Maximum number of turning points.
            Defaults to 5.
        axis (int, optional) : If 0, takes each row of the 2D array to be a signal.
            Else, takes each column of the 2D array to be a signal.
            Defaults to 0.

    Returns:
        return_val (bool) : True if the signal has less than max_turning_points turning points.
    """
    if len(signal.shape) == 2:
        if axis == 0:
            sigma = [sigma, 1]
        elif axis == 1:
            sigma = [1, sigma]
    elif len(signal.shape) > 2:
        raise NotImplementedError(f"{len(signal.shape)}D arrays are not supported")

    if axis > 1:
        raise NotImplementedError(f"Axis {axis} is not supported")

    tp = np.abs(np.diff(scipy.ndimage.gaussian_filter(signal, sigma), axis=axis)) < tol

    if len(signal.shape) == 1:
        return np.sum(tp[1:] > tp[:-1]) < max_turning_points
    elif len(signal.shape) == 2:
        if axis == 0:
            return np.all(np.sum(tp[:, 1:] > tp[:, :-1]) < max_turning_points)
        else:
            return np.all(np.sum(tp[1:, :] > tp[:-1, :]) < max_turning_points)
    raise ValueError("Signal is empty")


def check_realistic(signal, periodic_kwargs=None, tp_kwargs=None):
    """Checks if a signal is physiologically realistic

    Args:
        signal (ndarray) : 1D signal or 2D array of signals.
        periodic_kwargs (dict, optional) : Keyword arguments for the check_periodic function.
            Defaults to None.
        tp_kwargs (dict, optional) : Keyword arguments for the check_turning_points function.
            Defaults to None.

    Returns:
        return_val (bool) : True if patient is realistic, False otherwise.
    """
    if periodic_kwargs is None:
        periodic_kwargs = {}
    if tp_kwargs is None:
        tp_kwargs = {}

    periodic = check_periodic(signal, **periodic_kwargs)
    turning_points = check_turning_points(signal, **tp_kwargs)
    return periodic and turning_points


def remove_unrealistic(path, fields=("P", "Q"), **kwargs):
    """Removes unphysiological patients"""

    dirs_removed = 0
    for _dir in tqdm(VPD._get_dir_list(path)):
        _, _, solns = VPD.get_patient_data(_dir)
        for f in fields:
            if not check_realistic(solns[f], **kwargs):
                shutil.rmtree(_dir)
                dirs_removed += 1
                break

    print(f"{dirs_removed} directories removed.")
    return dirs_removed


def remove_unrealistic_from_toml(file="data/prune.toml"):
    """Removes unphysiological patients from config file"""
    _dict = toml.load(file)
    remove_unrealistic(**_dict)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        remove_unrealistic_from_toml(sys.argv[1])
    else:
        remove_unrealistic_from_toml()
