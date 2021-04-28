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
            ___3___
    ___1___/        ___4___
           \___2___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    daughters_v1 = np.array([2, 4, 0, 0, 0])
    daughters_v2 = np.array([3, 5, 0, 0, 0])
    daughters_v3 = np.array([0, 0, 0, 0, 0])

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


def test_Windkessel_Position():

    """Sets up vessels in the following structure:
            ___3___
    ___1___/        ___4___
           \___2___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    no_vessels = np.size(vessel_indexes)
    elems_per_vessel = 10
    gnode = np.zeros((no_vessels, 2), dtype=np.intc)
    gnode[:, 0] = np.arange(1, no_vessels * elems_per_vessel, elems_per_vessel)
    gnode[:, 1] = np.arange(
        elems_per_vessel, elems_per_vessel * no_vessels + 1, elems_per_vessel
    )

    gelem = np.copy(gnode)
    gelem[:, 0] -= np.arange(0, no_vessels)
    gelem[:, 1] -= np.arange(1, no_vessels + 1)

    vessel_terminals = np.array([0, 0, 1, 1, 1])

    pres_vec = np.arange(0, gelem[-1, 1])

    # These don't seem to do anything within the function
    R1 = np.ones(no_vessels)
    R2 = np.ones(no_vessels)
    R3 = np.ones(no_vessels)
    C1 = np.ones(no_vessels)
    C2 = np.ones(no_vessels)

    # Gets the values from the function
    (
        WKvec,
        same_R1,
        same_R2,
        same_R3,
        same_C1,
        same_C2,
        boundary_condition_cor1,
        boundary_condition_cor2,
        boundary_condition_cor3,
        Iwk,
        Jwk,
        Hwk,
        ila,
        ilb,
        ilc,
        ild,
        ile,
        ilf,
        ilg,
        IP,
    ) = mcf.Windkessel_Position(
        vessel_indexes,
        gnode,
        gelem,
        vessel_terminals,
        pres_vec,
        R1,
        R2,
        R3,
        C1,
        C2,
        vessel_terminals,
    )

    # Tests the Windkessel parameters
    assert np.all(same_R1 == R1)
    assert np.all(same_R2 == R2)
    assert np.all(same_R3 == R3)
    assert np.all(same_C1 == C1)
    assert np.all(same_C2 == C2)

    assert np.all(
        WKvec
        == np.array(
            [
                [
                    [29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57],
                    [45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58],
                ]
            ]
        )
    )
    assert np.all(boundary_condition_cor1 == np.array([[[46, 51, 56]]]))
    assert np.all(boundary_condition_cor2 == np.array([[[48, 53, 58]]]))
    assert np.all(boundary_condition_cor3 == np.array([[[49, 54, 59]]]))

    # Sets true vectorisation values
    true_Iwk = np.array(
        [
            [[29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57]],
            [[45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58]],
            [[29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57]],
            [[45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58]],
        ],
    )
    true_Jwk = np.array(
        [
            [[29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57]],
            [[29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57]],
            [[45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58]],
            [[45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58]],
        ],
    )

    true_Hwk = np.array(
        [
            [[29, 45, 47, 45, 47, 39, 50, 52, 50, 52, 49, 55, 57, 55, 57]],
            [[45, 47, 49, 46, 48, 50, 52, 54, 51, 53, 55, 57, 59, 56, 58]],
        ],
    )
    # Tests vectorisation values
    assert np.all(Iwk == true_Iwk)
    assert np.all(Jwk == true_Jwk)
    assert np.all(Hwk == true_Hwk)
    assert np.all(ila == np.arange(Iwk.shape[2]))
    ila = np.array(ila)
    assert np.all(ilb == ila[np.remainder(ila, 5) == 0])
    assert np.all(ilc == ila[np.remainder(ila, 5) == 1])
    assert np.all(ild == ila[np.remainder(ila, 5) == 2])
    assert np.all(ile == ila[np.remainder(ila, 5) == 3])
    assert np.all(ilf == ila[np.remainder(ila, 5) == 4])
    assert np.all(ilg == np.arange(int(Iwk.shape[2] / 5)))
    assert np.all(IP == np.array([[45, 47], [50, 52], [55, 57]]))


if __name__ == "__main__":

    print("Testing Mesh Creation Functions...")
    test_spatial_mesh()
    test_temporal_mesh()
    test_nodal_mesh()
    test_N_Lagrange()
    test_Init_Wavespeed()
    test_Windkessel_Position()
    print("Testing of Mesh Creation Functions Passed! Phew.")
