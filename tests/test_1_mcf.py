#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Mesh_Creation_Functions as mcf


def test_spatial_mesh():

    # Creates a linearly increasing radius and element length.
    no_elements = 10
    element_rad = np.arange(0, no_elements + 1, 1)
    element_length = np.ones(no_elements)

    # Creates the radii and length dictionaries
    r = {1: element_rad, 2: element_rad}
    L = {1: element_length, 2: element_length}

    dx = 0.5
    vessel_lengths = np.array([10, 20])
    vessel_no_elements = np.array(vessel_lengths / dx, dtype=np.intc) + 1

    x_uniform, position, rad, rad_all, v = mcf.spatial_mesh(r, L, dx, vessel_lengths)

    # Correct checks values are correct.
    assert np.all(x_uniform == np.arange(vessel_no_elements[-1]) * (dx / 2))
    assert np.all(position[0] == np.arange(vessel_no_elements[0]) * (dx))
    assert np.all(rad[0] == position[0])
    assert np.all(rad[1] == position[1])
    assert np.all(rad_all[: vessel_no_elements[0]] == rad[0])
    assert np.all(rad_all[vessel_no_elements[0] :] == rad[1])
    assert np.all(v == vessel_no_elements - 1)


if __name__ == "__main__":

    print("Testing Mesh Creation Functions...")
    test_spatial_mesh()
    print("Passed! Phew.")
