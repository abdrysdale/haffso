#! /usr/bin/env python
""" Preps the data for training a neural network to replace physical simulation """

# Module imports
import numpy as np
import dask.array as da
import h5py
from tqdm import tqdm
from loguru import logger


def scale_norm_array(array, headers=None, rm_cols=True):
    """Performs feature scaling, mean normalisation on array.

    Args:
        array (dask array): An array to be feature scaled and mean normalised.
        rm_cols (bool, optional) : If true, deletes columns with zero range.
        headers (ndarray, optional) : A 1D array of column headers.
            If None, then headers are not deleted.
            Defaults to None.

    Returns:
        return_dict (dict) : A diction containing:
            array (ndarray) A mean normalised and feature scaled version of the input.
            headers (ndarray, optional) : The list of headers with columns removed.
            means (ndarray) : An array of column means. 
            ranges (ndarray) : An array of column ranges. 
    """

    logger.debug("Performing feature scaling and mean normalisation")

    # For loop for handling of very large arrays
    indexes = []
    means = np.zeros(array.shape[1])
    ranges = np.zeros(array.shape[1])
    indexes_keep = np.ones(array.shape[1], dtype=bool)
    for i in tqdm(
        range(array.shape[1]), desc="Feature scaling and mean normalisation: "
    ):
        # Mean normalisation
        means[i] = da.mean(array[:, i])
        array[:, i] = da.compute(array[:, i] - means[i])

        # Feature scaling
        ranges[i] = da.compute(da.max(array[:, i]) - da.min(array[:, i]))[0]
        if ranges[i] != 0:  # Avoids dividing by zero errors
            array[:, i] = da.divide(array[:, i], ranges[i]).compute()
        else:
            indexes_keep[i] = False

    logger.info("Feature scaling and mean normalisation successful.")

    if rm_cols and indexes:
        logger.debug("Removing redundant columns...")
        return_array = array[:, indexes_keep]
        means = means[indexes_keep]
        ranges = ranges[indexes_keep]
    else:
        return_array = array

    # Creates return dictionary
    return_dict = {
            "scaled_data" : return_array,
            "means" : means,
            "ranges" : ranges,
    }

    if np.any(headers):
        return_dict["scaled_headers"] = headers[indexes_keep]

    return return_dict
