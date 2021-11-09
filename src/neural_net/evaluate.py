#! /usr/bin/env python
""" Compares the model results with the physics simulation"""


def scale_norm_inputs(input_vec, means, ranges, inverse=False):
    """Mean normalises and feature scales inputs from column means and ranges

    Args:
        input_vec (ndarray) : Input vector for the machine learning model.
        means (ndarray) : Column means.
        ranges (ndarray) : Column ranges.
        inverse (bool, optional) : If true, calculates the inverse.

    Returns:
        scaled_input_vec (ndarray) : A mean normalised and feature scaled input vector.
    """

    if not inverse:
        input_vec -= means
        input_vec[ranges != 0] /= ranges[ranges != 0]
    else:
        input_vec *= ranges
        input_vec += means

    return input_vec
