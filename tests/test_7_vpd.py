#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import VPD


def test_get_sample_from_distribution_array():

    rows = 10
    distribution_array = np.random.rand(rows, 2)
    distribution_array[:, 0] *= np.arange(rows)  # Adds an increasing trend
    distribution_array[0, 1] = 0  # Fixes the first value

    sample_array = VPD.get_sample_from_distribution_array(distribution_array)

    # Checks some features
    assert sample_array.size == rows
    assert sample_array[0] == distribution_array[0, 0]
    assert sample_array[-1] > sample_array[1]


def test_get_sample_from_distribution_dict():

    # Sets up distribution dictionary.
    # Single values represent constant.
    # Two values represent mean and standard deviation respectively.
    distribution_dict = {
        "const_1": 0,
        "var_1": [1, 1e-10],
        "var_2": [100, 1],
        "const_2": 7,
    }

    # Gets the returned sample
    sample_dict = VPD.get_sample_from_distribution_dict(distribution_dict)

    # Checks constants are constants
    assert distribution_dict["const_1"] == sample_dict["const_1"]
    assert distribution_dict["const_2"] == sample_dict["const_2"]

    # Checks var_1 sample is close to var_1 mean
    assert np.abs(distribution_dict["var_1"][0] - sample_dict["var_1"]) < 1e-8

    # Checks var_2 is in the right region
    assert 150 > sample_dict["var_2"] > 50


if __name__ == "__main__":

    logger.debug("Testing VPD...")
    test_get_sample_from_distribution_dict()
    test_get_sample_from_distribution_array()
    logger.info("VPD passed!")
