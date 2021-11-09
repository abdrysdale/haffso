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
        array (numpy array): A mean normalised and feature scaled version of the input.
    """

    logger.debug("Performing feature scaling and mean normalisation")

    # For loop for handling of very large arrays
    indexes = []
    for i in tqdm(
        range(array.shape[1]), desc="Feature scaling and mean normalisation: "
    ):
        # Mean normalisation
        array[:, i] = da.compute(array[:, i] - da.mean(array[:, i]))

        # Feature scaling
        array_range = da.compute(da.max(array[:, i]) - da.min(array[:, i]))[0]
        if array_range != 0:  # Avoids dividing by zero errors
            array[:, i] = da.divide(array[:, i], array_range).compute()
        else:
            indexes.append(i)

    logger.info("Feature scaling and mean normalisation successful.")

    if rm_cols and indexes:
        logger.debug("Removing redundant columns...")
        indexes_keep = np.ones(array.shape[1], dtype=bool)  # Creates a boolean mask
        indexes_keep[indexes] = False
        return_array = array[:, indexes_keep]
    else:
        return_array = array

    if np.any(headers):
        headers = headers[indexes_keep]
        return return_array, headers

    return array
