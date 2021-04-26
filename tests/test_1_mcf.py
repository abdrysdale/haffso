#! /usr/bin/end python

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


def test_temporal_mesh():

    dt = 0.5
    steps = 100
    t = np.cumsum(np.random.rand(steps))
    inflow = t
    inletp = t
    LV_pres = t

    (
        dt,
        t,
        k,
        inflow_interpolated,
        inletp_interpolated,
        LV_pres_interpolated,
    ) = mcf.temporal_mesh(dt, t, inflow, inletp, LV_pres)

    assert np.all(inflow_interpolated == np.arange(0, t[-1] + dt, dt))
    assert np.all(inletp_interpolated == np.arange(0, t[-1] + dt, dt))
    assert np.all(LV_pres_interpolated == np.arange(0, t[-1] + dt, dt))


def test_nodal_mesh():
    """Sets up vessels in the following structure:
            ___2___
    ___1___/        ___4___
           \___3___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    no_vessel_elem_array = 2 ** (vessel_indexes + 2)
    radii_array = np.random.rand(np.sum(no_vessel_elem_array))
    vessel_lengths = np.ones(np.size(vessel_indexes)) * no_vessel_elem_array
    daughters_v1 = np.array([2, 3, 0, 0, 0])
    daughters_v2 = np.array([0, 0, 0, 0, 0])
    daughters_v3 = np.array([4, 5, 0, 0, 0])

    # Gets the vessel node mesh values
    (
        vsl_area,
        no_pres_nodes,
        no_flow_nodes,
        no_ttl_elem,
        elem_lengths,
        beg_end_nodes,
        beg_end_elem,
        pres_vec,
        upwind,
        downwind,
        inode,
        flow_vec,
    ) = mcf.nodal_mesh(
        vessel_indexes,
        no_vessel_elem_array,
        radii_array,
        vessel_lengths,
        daughters_v1,
        daughters_v2,
        daughters_v3,
    )

    # Checks the specific values
    assert np.all(vsl_area == np.pi * (radii_array ** 2))
    assert no_ttl_elem == np.sum(no_vessel_elem_array)
    assert np.all(no_pres_nodes == no_ttl_elem + np.size(vessel_indexes))
    assert np.all(no_flow_nodes == no_ttl_elem * 2)
    assert np.all(elem_lengths == np.ones(no_ttl_elem))

    # Checks start and end values and assumes middle is correct
    assert np.all(beg_end_nodes[0] == [1, no_vessel_elem_array[0] + 1])
    assert np.all(beg_end_nodes[:, 1] - beg_end_nodes[:, 0] == no_vessel_elem_array)
    assert np.all(beg_end_elem[0] == [1, no_vessel_elem_array[0]])
    assert np.all(beg_end_elem[:, 1] - beg_end_elem[:, 0] == no_vessel_elem_array - 1)

    # Checks specific values
    assert np.all(pres_vec[:, 0] == np.arange(0, no_pres_nodes))

    # Checks shape and assumes the values are correct
    assert np.all(upwind.shape == pres_vec.shape)
    assert np.all(downwind.shape == upwind.shape)
    assert np.all(inode.shape == elem_lengths.shape)

    # Checks specific values
    assert np.all(flow_vec == np.arange(no_flow_nodes))


def test_N_Lagrange():

    """Sets up vessels in the following structure:
            ___2___
    ___1___/        ___4___
           \___3___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    daughters_v1 = np.array([2, 3, 0, 0, 0])
    daughters_v2 = np.array([0, 0, 0, 0, 0])
    daughters_v3 = np.array([4, 5, 0, 0, 0])

    # Gets values from N_Lagrange function
    (
        parent_vessel_indexes,
        daughter_vessel_indexes,
        no_lag_mult,
        no_junctions,
    ) = mcf.N_Lagrange(daughters_v1, daughters_v2, daughters_v3, vessel_indexes)

    # Tests daughter vessel indexes
    # @todo calculate order not just numbers for daughter_vessel_indexes
    assert np.all(
        daughter_vessel_indexes[:, 0][daughter_vessel_indexes[:, 0] > 0]
        == daughters_v1[daughters_v1 > 0]
    )
    assert np.all(
        daughter_vessel_indexes[:, 1][daughter_vessel_indexes[:, 1] > 0]
        == daughters_v2[daughters_v2 > 0]
    )
    assert np.all(
        daughter_vessel_indexes[:, 2][daughter_vessel_indexes[:, 2] > 0]
        == daughters_v3[daughters_v3 > 0]
    )

    # Test parent vessel indexes
    # @todo figure out exactly how parent_vessel_indexes are calculated.
    assert np.all(parent_vessel_indexes == np.array([[1, 0, 0], [2, 0, 0]]))

    # Tests number of junctions and Lagrange multipliers
    assert no_lag_mult == 4
    assert no_junctions == 2


def test_Init_Wavespeed():

    # Tests with simplified values
    elem_area = np.random.rand(10)
    rho = 2 / 3
    c0sq, Z0 = mcf.Init_Wavespeed(elem_area, rho, k1=1 / 1e6, k2=1, k3=1 / 1e4)

    assert np.all(c0sq == np.exp(np.sqrt(elem_area / np.pi)) + 1)
    assert np.all(Z0 == rho * (np.sqrt(c0sq) / elem_area))


if __name__ == "__main__":

    print("Testing Mesh Creation Functions...")
    test_spatial_mesh()
    test_temporal_mesh()
    test_nodal_mesh()
    test_N_Lagrange()
    test_Init_Wavespeed()
    print("Testing of Mesh Creation Functions Passed! Phew.")
