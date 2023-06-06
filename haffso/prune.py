"""Functions for pruning signals"""

# Local imports
import os
import sys
import shutil
import logging

# Module imports
import numpy as np
import scipy.ndimage
from tqdm import tqdm
import toml

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from haffso import VPD

logger = logging.getLogger(__name__)


def check_periodic(signal, max_idx=None, tol=0.1, axis=0):
    """Checks if a signal is periodic

    Args:
        signal (ndarray) : A 1D signal or a matrix of 1D signals.
        max_idx (int, optional) : Only checks the first elements of the array up to max_idx.
            Defaults to None.
        tol (float, optional) : Absolute tolerance between the first and last values.
            Defaults to 0.1
        axis (int, optional) : If 0, takes each row of the 2D array to be a signal.
            Else, takes each column of the 2D array to be a signal.
            Defaults to 0.

    Returns:
        return_val (bool) : True if the signal is periodic, False otherwise.
    """
    if len(signal.shape) == 1:
        if signal[0] != 0:
            return np.abs(signal[0] - signal[-1]) / signal[0] < tol
        return np.abs(signal[0] - signal[-1]) / np.max(signal) < tol
    elif len(signal.shape) == 2:
        if axis == 0:
            if max_idx is None:
                if np.all(signal[:, 0] != 0):
                    return np.all(
                        np.abs(signal[:, 0] - signal[:, -1]) / signal[:, 0] < tol
                    )
                return np.all(
                    np.abs(signal[:, 0] - signal[:, -1]) / np.max(signal, axis=1) < tol
                )
            if np.all(signal[:, 0] != 0):
                return np.all(
                    np.abs(signal[:max_idx, 0] - signal[:max_idx, -1])
                    / signal[:max_idx, 0]
                    < tol
                )
            return np.all(
                np.abs(signal[:max_idx, 0] - signal[:max_idx, -1])
                / np.max(signal[:max_idx, :], axis=1)
                < tol
            )
        elif axis == 1:
            if max_idx is None:
                if np.all(signal[0, :] != 0):
                    return np.all(
                        np.abs(signal[0, :] - signal[-1, :]) / signal[0, :] < tol
                    )
                return np.all(
                    np.abs(signal[0, :] - signal[-1, :]) / np.max(signal, axis=0) < tol
                )
            if np.all(signal != 0):
                return np.all(
                    np.abs(signal[0, :max_idx] - signal[-1, :max_idx])
                    / signal[0, :max_idx]
                    < tol
                )
            return np.all(
                np.abs(signal[0, :max_idx] - signal[-1, :max_idx])
                / np.max(signal[:, :max_idx], axis=0)
                < tol
            )
        else:
            raise NotImplementedError(f"Axis {axis} is not supported")
    else:
        raise NotImplementedError(f"{len(signal.shape)}D arrays are not supported")


def check_turning_points(
    signal, max_idx=None, tol=1e-3, sigma=2, max_turning_points=5, axis=0
):
    """Checks if a signal doesn't have too many turning points

    Args:
        signal (ndarray) : A 1D signal or a matrix of 1D signals.
        max_idx (int, optional) : Only checks the first elements of the array up to max_idx.
            Defaults to None.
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
            if max_idx is None:
                return np.all(np.sum(tp[:, 1:] > tp[:, :-1]) < max_turning_points)
            return np.all(
                np.sum(tp[:max_idx, 1:] > tp[:max_idx, :-1]) < max_turning_points
            )
        else:
            if max_idx is None:
                return np.all(np.sum(tp[1:, :] > tp[:-1, :]) < max_turning_points)
            return np.all(
                np.sum(tp[1:, :max_idx] > tp[:-1, :max_idx]) < max_turning_points
            )
    raise ValueError("Signal is empty")


def check_realistic(
    signal, vboundaries=None, periodic_kwargs=None, tp_kwargs=None, pop_kwargs=None
):
    """Checks if a signal is physiologically realistic

    Args:
        signal (ndarray) : 1D signal or 2D array of signals.
        vboundaries (ndarray, optional) : The start and end point of each vessel as an Nx2 array.
            If None, will not perform population checks.
        periodic_kwargs (dict, optional) : Keyword arguments for the check_periodic function.
            Defaults to None.
        tp_kwargs (dict, optional) : Keyword arguments for the check_turning_points function.
            Defaults to None.
        pop_kwargs (dict, optional) : Keyword arguments for the population checking.
            Defaults to None.

    Returns:
        return_val (bool) : True if patient is realistic, False otherwise.
    """
    if periodic_kwargs is None:
        periodic_kwargs = {}
    if tp_kwargs is None:
        tp_kwargs = {}

    max_idx = np.max(vboundaries)

    periodic = check_periodic(signal, max_idx=max_idx, **periodic_kwargs)
    turning_points = check_turning_points(signal, max_idx=max_idx, **tp_kwargs)
    if vboundaries is not None:
        likely_in_population = check_based_on_population(
            signal, vboundaries, **pop_kwargs
        )
    else:
        logger.debug("Periodic: %s\nTunring Points: %s", periodic, turning_points)
        return periodic and turning_points
    logger.debug(
        "Periodic: %s\nTunring Points: %s\nPopulation: %s",
        periodic,
        turning_points,
        likely_in_population,
    )
    return periodic and turning_points and likely_in_population


def remove_unrealistic(path, fields=("P", "Q"), **kwargs):
    """Removes unphysiological patients"""

    # Initialises the random number generator
    kwargs["pop_kwargs"] = kwargs.get("pop_kwargs", dict())
    kwargs["pop_kwargs"]["rng"] = np.random.default_rng(
        seed=kwargs["pop_kwargs"].get("seed", None)
    )
    kwargs["pop_kwargs"].pop("seed")

    dirs_removed = 0
    for _dir in tqdm(VPD._get_dir_list(path)):
        try:
            _, _, solns = VPD.get_patient_data(_dir)
            for f in fields:
                if f == "P":
                    boundaries = solns["global_elems"]
                elif f == "Q":
                    boundaries = solns["global_nodes"]

                if not check_realistic(solns[f], boundaries, **kwargs):
                    shutil.rmtree(_dir)
                    dirs_removed += 1
                    break
        except FileNotFoundError as error:
            logger.warning(error)
            shutil.rmtree(_dir)
            logger.warning("%s has been removed", _dir)
            dirs_removed += 1

    print(f"{dirs_removed} directories removed.")
    return dirs_removed


def check_based_on_population(
    soln, boundaries, vidx, mean, sd, rng, metric="min", axis=0
):
    """Checks the solution is likely to be within the population

    A random number is generated from a normal distribution with the prescribed mean and standard deviation.
    If the absolute diffence between the mean and the random is greater than or equal to the
    absolute difference between the solution metric and the mean then True is returned. Else false.

    In essence, generates a random number from the distribution and then determines is the random number
    more less likely to appear from the distribution than the solution metric. If so, returns True and
    otherwise returns False.


    Args:
        soln (ndarray) : The array to check.
        boundaries (ndarray) : The start end locations of each vessel in an N by 2 ndarray.
        vidx (ndarray) : The vessel index to check.
        mean (float) : The population mean.
        sd (float) : The population standard deviation.
        rng (np.random.default_rng()) : The random number generator. Must have a method ".normal()".
            Which takes the arguments "loc" for the mean and "scale" for the standard deviation.
        metric (str, optional) : Whether to compare the minimum ("min") or maximum ("max") value of soln to the
            population values. Defaults to "min". If metric is "none", will return True.
            Use this to disable population checking.
        axis (int, optional) : If 0, takes each row of the 2D array to be a signal.
            Else, takes each column of the 2D array to be a signal.
            Defaults to 0.

    Returns:
        return value (bool) : True if the patient is likely to be within the population, false otherwise.
    """
    # Gets the metric
    if metric == "min":
        _metric = np.min
    elif metric == "max":
        _metric = np.max
    elif metric == "none":
        return True
    else:
        logger.critical("Unrecognised metric %s", metric)
        raise NotImplementedError

    # Gets the midpoint for the vessel position
    indexes = int(boundaries[vidx, 0] / 2 + boundaries[vidx, 1] / 2)

    if len(soln.shape) == 1:
        val = _metric(soln[indexes])
    elif len(soln.shape) == 2:
        if axis == 0:
            val = _metric(soln[indexes, :])
        elif axis == 1:
            val = _metric(soln[:, indexes])
        else:
            logger.critical("Axis %s is not currently supported", axis)
            raise NotImplementedError
    else:
        logger.critical(
            "%s dimensional arrays are not currently supported", length(soln.shape)
        )
        raise NotImplementedError

    rand_num = rng.normal(loc=mean, scale=sd)

    return np.abs(val - mean) <= np.abs(rand_num - mean)


def remove_unrealistic_from_toml(file="data/prune.toml"):
    """Removes unphysiological patients from config file"""
    _dict = toml.load(file)
    remove_unrealistic(**_dict)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        remove_unrealistic_from_toml(sys.argv[1])
    else:
        remove_unrealistic_from_toml()
