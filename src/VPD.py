""" A set of functions used to build a virtual patient database """

#! /usr/bin/env python

# Python imports
import sys
import os

# Module imports
import numpy as np
import pandas as pd
import toml
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

# Generates model parameter files from main toml file.
def get_sample_from_distribution_dict(distrubition_dict):
    """Gets a sample from a distribution.

    Args:
        distrubition_dict (dict) : A dictionary to represent the distribution.
            Single valued variables are taken as constants.
            Two valued list variables are taken as mean and standard deviation respectively.
    Returns:
        sample_dict (dict) : A dictionary as a sample from the distribution.
    """

    # Iterates over the dictionary checking if the keys are constants or variables
    # For variables, fills the sample dictionary with a sample from the distribution.
    # For constants, fills the sample dictionary with the constant value.
    sample_dict = dict(distrubition_dict)
    for key in distrubition_dict:
        value = distrubition_dict[key]

        # Checks if the value is a variable
        if isinstance(value, list):
            if len(value) == 2:
                sample_dict[key] = np.random.default_rng().normal(
                    loc=value[0],
                    scale=value[1],
                    size=None,
                )

            # Currently, only values of length 1 or 2 make sense
            elif len(value) > 2:
                logger.critical(
                    f"{key} has value {value}\n"
                    f"Expected size of 1 or 2 but got {len(value)}\n"
                )
                raise NotImplementedError

    return sample_dict


def get_sample_from_distribution_array(distribution_array):
    """Gets a single sample from a distribution array

    Args:
        distribution_array (ndarray) : A Nx2 array containing the means and
            standard deviations for a parameter.

    Returns:
        sample_array (ndarray) A Nx1 array containing the samples.
    """

    sample_array = np.random.default_rng().normal(
        loc=distribution_array[:, 0],
        scale=distribution_array[:, 1],
        size=distribution_array.shape[0],
    )

    logger.debug(sample_array)
    return sample_array
