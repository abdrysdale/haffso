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
    no_vessel_elem_array = np.ones(np.size(vessel_indexes), dtype=np.intc) * 10
    radii_array = np.random.rand(np.sum(no_vessel_elem_array) + np.size(vessel_indexes))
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

    # Checks all the shape values
    assert np.all(vsl_area == np.pi * (radii_array ** 2))
    assert no_ttl_elem == np.sum(no_vessel_elem_array)
    assert np.all(no_pres_nodes == no_ttl_elem + np.size(vessel_indexes))
    assert np.all(no_flow_nodes == no_ttl_elem * 2)
    assert np.all(elem_lengths == np.ones(no_ttl_elem))

    # Checks all start and end nodes and element values
    beg_end_elem_true = np.ones((np.size(vessel_indexes), 2), dtype=np.intc)
    beg_end_elem_true[:, 1] = np.cumsum(no_vessel_elem_array)
    beg_end_elem_true[1:, 0] = beg_end_elem_true[:-1, 1] + 1
    assert np.all(beg_end_elem == beg_end_elem_true)

    beg_end_nodes_true = np.ones((np.size(vessel_indexes), 2), dtype=np.intc)
    beg_end_nodes_true[:, 1] = np.cumsum(no_vessel_elem_array + 1)
    beg_end_nodes_true[:, 0] = beg_end_nodes_true[:, 1] - no_vessel_elem_array
    assert np.all(beg_end_nodes == beg_end_nodes_true)

    # Checks all pressure vector values
    assert np.all(pres_vec[:, 0] == np.arange(0, no_pres_nodes))

    # Checks all upwind, downwind and inode values
    upwind_true = np.arange(beg_end_elem[-1, 1] + np.size(vessel_indexes))
    downwind_true = np.arange(beg_end_elem[-1, 1] + np.size(vessel_indexes))
    for i in range(beg_end_elem.shape[0]):
        upwind_true[beg_end_elem[i, 1] + 1 + i :] = upwind_true[
            beg_end_elem[i, 1] + i : -1
        ]
        downwind_true[beg_end_elem[i, 1] + i :] = downwind_true[
            beg_end_elem[i, 1] - 1 + i : -1
        ]
    upwind_true[1:] = upwind_true[:-1]
    upwind_true = np.array(upwind_true, ndmin=2).T
    downwind_true = np.array(downwind_true, ndmin=2).T
    assert np.all(upwind == upwind_true)
    assert np.all(downwind == downwind_true)

    inode_true = np.arange(1, beg_end_nodes[-1, 1] + 1)
    inode_true = np.delete(inode_true, np.searchsorted(inode_true, beg_end_nodes[:, 1]))
    inode_true = np.array(inode_true, ndmin=2).T
    assert np.all(inode_true == inode)

    # Checks all flow vector values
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
    daughter_vessel_indexes_true = np.zeros((no_junctions, 3))
    for i in range(no_junctions):
        daughter_vessel_indexes_true[i, 0] = daughters_v1[i]
        daughter_vessel_indexes_true[i, 1] = daughters_v2[i]
        daughter_vessel_indexes_true[i, 2] = daughters_v3[i]

    assert np.all(daughter_vessel_indexes == daughter_vessel_indexes_true)

    # Test parent vessel indexes
    parent_vessel_indexes_true = np.zeros((no_junctions, 3))
    parent_vessel_indexes_true[:, 0] = vessel_indexes[daughters_v1 > 0]
    assert np.all(parent_vessel_indexes == parent_vessel_indexes_true)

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

    # Tests the Windkessel vector
    size_att = np.sum(vessel_terminals)
    ap_init = max(pres_vec) + 1

    WKvec_true = np.zeros((1, 2, 5 * size_att), dtype=np.intc)

    wkvec_r0 = np.zeros((size_att, 5))
    wkvec_r0[:, 0] = gnode[np.nonzero(vessel_terminals), 1] - 1
    wkvec_r0 = wkvec_r0 + [0, ap_init, ap_init + 2, ap_init, ap_init + 2]
    wkvec_r0[:, 1:] = wkvec_r0[:, 1:] + np.arange(0, size_att)[..., None] * 5

    wkvec_r1 = np.ones((size_att, 5)) * ap_init
    wkvec_r1 = wkvec_r1 + np.arange(size_att)[..., None] * 5
    wkvec_r1 = wkvec_r1 + [0, 2, 4, 1, 3]

    WKvec_true[0, 0, :] = wkvec_r0.reshape(5 * size_att)
    WKvec_true[0, 1, :] = wkvec_r1.reshape(5 * size_att)
    assert np.all(WKvec == WKvec_true)

    # Tests all the boundary condition values
    bc_cor1_true = np.ones((1, 1, size_att)) * (ap_init + 1) + np.arange(size_att) * 5
    bc_cor2_true = np.ones((1, 1, size_att)) * (ap_init + 3) + np.arange(size_att) * 5
    bc_cor3_true = np.ones((1, 1, size_att)) * (ap_init + 4) + np.arange(size_att) * 5
    assert np.all(boundary_condition_cor1 == bc_cor1_true)
    assert np.all(boundary_condition_cor2 == bc_cor2_true)
    assert np.all(boundary_condition_cor3 == bc_cor3_true)

    # Sets true vectorisation values
    true_Iwk = np.zeros((2 * WKvec.shape[1], WKvec.shape[0], WKvec.shape[2]))
    true_Iwk[:2, 0, :] = WKvec[0, :, :]
    true_Iwk[2:, 0, :] = WKvec[0, :, :]

    true_Jwk = np.zeros((2 * WKvec.shape[1], WKvec.shape[0], WKvec.shape[2]))
    true_Jwk[[0, 2], 0, :] = WKvec[0, :, :]
    true_Jwk[[1, 3], 0, :] = WKvec[0, :, :]

    true_Hwk = WKvec.reshape((WKvec.shape[1], WKvec.shape[0], WKvec.shape[2]))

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

    IP_true = (
        np.zeros((size_att, 2))
        + [ap_init, ap_init + 2]
        + np.arange(size_att)[..., None] * 5
    )
    assert np.all(IP == IP_true)


def test_allelem():

    """Sets up vessels in the following structure:
            ___2___
    ___1___/        ___4___
           \___3___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    no_vessel_elem_array = np.ones(np.size(vessel_indexes), dtype=np.intc) * 10
    radii_array = np.random.rand(np.sum(no_vessel_elem_array))
    vessel_lengths = np.ones(np.size(vessel_indexes)) * no_vessel_elem_array
    no_vessels = np.size(vessel_indexes)
    no_elements = np.sum(no_vessel_elem_array)

    # Creates all start and end nodes and element values
    beg_end_elem = np.ones((no_vessels, 2), dtype=np.intc)
    beg_end_elem[:, 1] = np.cumsum(no_vessel_elem_array)
    beg_end_elem[1:, 0] = beg_end_elem[:-1, 1] + 1

    beg_end_nodes = np.ones((no_vessels, 2), dtype=np.intc)
    beg_end_nodes[:, 1] = np.cumsum(no_vessel_elem_array + 1)
    beg_end_nodes[:, 0] = beg_end_nodes[:, 1] - no_vessel_elem_array

    # Creates all upwind, downwind and inode values
    upwind = np.arange(beg_end_elem[-1, 1] + no_vessels)
    downwind = np.arange(beg_end_elem[-1, 1] + no_vessels)
    for i in range(beg_end_elem.shape[0]):
        upwind[beg_end_elem[i, 1] + 1 + i :] = upwind[beg_end_elem[i, 1] + i : -1]
        downwind[beg_end_elem[i, 1] + i :] = downwind[beg_end_elem[i, 1] - 1 + i : -1]
    upwind[1:] = upwind[:-1]
    upwind = np.array(upwind, ndmin=2).T
    downwind = np.array(downwind, ndmin=2).T

    inode = np.arange(1, beg_end_nodes[-1, 1] + 1)
    inode = np.delete(inode, np.searchsorted(inode, beg_end_nodes[:, 1]))
    inode = np.array(inode, ndmin=2).T

    # Creates pressure, flow and area vectors
    flow_vec = np.arange(2 * no_elements)
    pres_vec = np.arange(no_elements + no_vessels)
    pres_vec = np.array(pres_vec, ndmin=2).T
    elem_area = np.random.rand(no_elements + no_vessels)
    elem_lengths = np.ones(no_elements)

    # Gets new element values
    (
        elem_area_rtn,
        elem_lengths_rtn,
        inode1,
        Avec1,
        Qvec1,
        upwind_rtn,
        downwind_rtn,
    ) = mcf.allelem(
        elem_area,
        no_elements,
        elem_lengths,
        inode,
        flow_vec,
        pres_vec,
        upwind,
        downwind,
    )

    # Checks values with true values
    assert np.all(elem_area_rtn[0, 0, :] == elem_area[pres_vec[inode] - 1][:, 0, 0].T)
    assert np.all(elem_area_rtn[0, 1, :] == elem_area[pres_vec[inode]][:, 0, 0].T)
    assert np.all(inode1[0, 0, :] == inode.T - 1)
    assert np.all(Avec1[0, 0, :] == pres_vec[inode].T[0, 0, :] - 1)
    assert np.all(Avec1[0, 1, :] == pres_vec[inode].T[0, 0, :])
    assert np.all(
        Qvec1 == np.array([[flow_vec[flow_vec % 2 == 0], flow_vec[flow_vec % 2 == 1]]])
    )
    assert np.all(
        upwind_rtn
        == np.array([[upwind[inode].T[0, 0, :] - 1, upwind[inode].T[0, 0, :]]])
    )
    assert np.all(
        downwind_rtn
        == np.array([[downwind[inode].T[0, 0, :] - 1, downwind[inode].T[0, 0, :]]])
    )


def test_lagrange_multipliers():

    """Sets up vessels in the following structure:
            ___2___
    ___1___/        ___4___
           \___3___/
                   \___5___
    """
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    no_vessel_elem_array = np.ones(np.size(vessel_indexes), dtype=np.intc) * 10
    radii_array = np.random.rand(np.sum(no_vessel_elem_array))
    vessel_lengths = np.ones(np.size(vessel_indexes)) * no_vessel_elem_array
    no_vessels = np.size(vessel_indexes)
    no_elements = np.sum(no_vessel_elem_array)

    # Lagrange variables
    no_junctions = 2
    no_lag_mult = 4

    # Creates the parent and daughter vessel indexes
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    daughters_v1 = np.array([2, 4, 0, 0, 0])
    daughters_v2 = np.array([3, 5, 0, 0, 0])
    daughters_v3 = np.array([0, 0, 0, 0, 0])

    daughter_vessel_indexes = np.zeros((no_junctions, 3), dtype=np.intc)
    for i in range(no_junctions):
        daughter_vessel_indexes[i, 0] = daughters_v1[i]
        daughter_vessel_indexes[i, 1] = daughters_v2[i]
        daughter_vessel_indexes[i, 2] = daughters_v3[i]

    parent_vessel_indexes = np.zeros((no_junctions, 3), dtype=np.intc)
    parent_vessel_indexes[:, 0] = vessel_indexes[daughters_v1 > 0]

    # Creates the pressure vector
    pres_vec = np.arange(no_elements + no_vessels)
    pres_vec = np.array(pres_vec, ndmin=2).T

    Terminal = daughters_v1 / daughters_v1
    Terminal[np.isnan(Terminal)] = 0
    pres_max = max(pres_vec) + np.sum(Terminal) * 5

    # Creates all start and end nodes and element values
    beg_end_elem = np.ones((no_vessels, 2), dtype=np.intc)
    beg_end_elem[:, 1] = np.cumsum(no_vessel_elem_array)
    beg_end_elem[1:, 0] = beg_end_elem[:-1, 1] + 1

    beg_end_nodes = np.ones((no_vessels, 2), dtype=np.intc)
    beg_end_nodes[:, 1] = np.cumsum(no_vessel_elem_array + 1)
    beg_end_nodes[:, 0] = beg_end_nodes[:, 1] - no_vessel_elem_array

    (KLM, ILM, JLM, HLM, FLMvecq, FLMvecp,) = mcf.lagrange_multipliers(
        pres_vec,
        daughter_vessel_indexes,
        parent_vessel_indexes,
        pres_max,
        beg_end_nodes,
        beg_end_elem,
        no_junctions,
        no_lag_mult,
    )

    # Checks all values Lagrange values
    KLM_true = np.zeros((no_junctions, 4))
    KLM_true = np.add(KLM_true, [1, -1, 1, -1]).reshape(no_junctions * 4)
    assert np.all(KLM == KLM_true)

    ILM_true = np.ones((2 * no_junctions, 2)) * (pres_max + 1)
    ILM_true = ILM_true + np.arange(2 * no_junctions)[..., None]
    ILM_true = ILM_true.reshape(no_junctions * 4)
    assert np.all(ILM == ILM_true)

    JLM_true = np.zeros((2, 2 * no_junctions))
    JLM_true[:, 0] = beg_end_nodes[parent_vessel_indexes[:, 0] - 1, 1]
    JLM_true[:, 1] = beg_end_nodes[daughter_vessel_indexes[:, 0] - 1, 0]
    JLM_true[:, 2] = JLM_true[:, 0]
    JLM_true[:, 3] = beg_end_nodes[daughter_vessel_indexes[:, 1] - 1, 0]
    JLM_true = JLM_true.reshape(4 * no_junctions)
    assert np.all(JLM == JLM_true)

    HLM_true = np.ones(no_junctions * 2) * (pres_max + 1)
    HLM_true = HLM_true + np.arange(no_junctions * 2)
    assert np.all(HLM == HLM_true)

    FLMvecp_true = np.zeros((2 * no_junctions, 2), dtype=np.intc)
    FLMvecp_true[:, 1] = JLM_true.reshape(2 * no_junctions, 2)[:, 1]
    FLMvecp_true[:, 0] = JLM_true.reshape(2 * no_junctions, 2)[:, 0]
    assert np.all(FLMvecp == FLMvecp_true)

    FLMvecq_true = np.zeros((no_junctions * 2, 2))
    FLMvecq_true[:, 1] = (
        beg_end_elem[daughter_vessel_indexes[:, [0, 1]] - 1, 0] * 2 - 1
    ).reshape(no_junctions * 2)
    FLMvecq_true[:, 0] = (
        np.zeros((no_junctions, 2))
        + (beg_end_elem[parent_vessel_indexes[:, 0] - 1, 1][..., None]) * 2
    ).reshape(no_junctions * 2)
    assert np.all(FLMvecq == FLMvecq_true)


if __name__ == "__main__":

    print("Testing Mesh Creation Functions...")
    test_spatial_mesh()
    test_temporal_mesh()
    test_nodal_mesh()
    test_N_Lagrange()
    test_Init_Wavespeed()
    test_Windkessel_Position()
    test_allelem()
    test_lagrange_multipliers()
    print("Testing of Mesh Creation Functions Passed! Phew.")
