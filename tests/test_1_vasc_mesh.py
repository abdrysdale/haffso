#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Vasculature_Mesh


def test_spatial_mesh():

    # Creates a linearly increasing radius and element length.
    no_elements = 10
    element_area = np.arange(0, no_elements + 1, 1)
    element_length = np.ones(no_elements)
    dx = 1
    vessel_lengths = np.array([10, 20])

    # Creates the radii and length dictionaries
    L = {1: element_length, 2: 2 * element_length}
    A = {1: element_area, 2: 2 * element_area}

    # Calculates the number of elements per vessel
    vessel_no_elements = np.ceil(vessel_lengths / dx)
    vessel_no_elements += np.mod(vessel_no_elements, 2)
    vessel_no_elements = vessel_no_elements.astype(np.intc)

    # Sets the object variables
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.elem_lengths_dict = L
    vasc_mesh.elem_area_dict = A
    vasc_mesh.dx = dx
    vasc_mesh.Length = vessel_lengths

    # Performs the spatial mesh
    vasc_mesh.spatial_mesh()

    # Updates the variables
    x_uniform = vasc_mesh.x_uniform
    position = vasc_mesh.position
    area_all = vasc_mesh.A0
    v = vasc_mesh.no_v_elem

    # Correct checks values are correct.
    x_uniform_true = np.linspace(
        0,
        np.cumsum(L[2])[-1],
        endpoint=True,
        num=vessel_no_elements[-1] + 1,
    )
    assert np.all(x_uniform == x_uniform_true)
    assert np.all(v == vessel_no_elements)
    assert np.all(area_all[: vessel_no_elements[0] + 1] == A[1])
    assert np.all(
        area_all[vessel_no_elements[0] + 1 :] == np.arange(A[2][0], A[2][-1] + dx, dx)
    )


def test_temporal_mesh():

    dt = 0.5
    steps = 100
    t = np.cumsum(np.random.rand(steps))
    inflow = t
    inlet_pres = t
    outlet_pres = t

    # Sets the object variables
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.dt = dt
    vasc_mesh.t = t
    vasc_mesh.inflow = inflow
    vasc_mesh.inlet_pres = inlet_pres
    vasc_mesh.outlet_pres = outlet_pres

    # Updates the variables
    vasc_mesh.temporal_mesh()
    dt = vasc_mesh.dt
    t = vasc_mesh.t
    k = vasc_mesh.k
    inflow_interpolated = vasc_mesh.inflow
    inlet_pres_interpolated = vasc_mesh.inlet_pres
    outlet_pres_interpolated = vasc_mesh.outlet_pres

    # Tests outcomes
    inflow_true = np.linspace(
        0,
        t[-1],
        num=int(np.ceil(t[-1] / dt)) + 1,
        endpoint=True,
    )
    assert np.all(inflow_interpolated == inflow_true)
    assert np.all(inlet_pres_interpolated == inflow_true)
    assert np.all(outlet_pres_interpolated == inflow_true)


def test_viscoelasticity_pos_vector():

    # Defines variables
    vessel_indexes = np.array([1, 2, 3, 4, 5])
    no_vessels = np.size(vessel_indexes)
    Length = np.array([1, 2, 3, 4, 5])
    vessel_type = np.random.randint(1, high=5, size=5)
    elems_per_vessel = 10
    global_nodes = np.zeros((no_vessels, 2), dtype=np.intc)
    global_nodes[:, 0] = np.arange(1, no_vessels * elems_per_vessel, elems_per_vessel)
    global_nodes[:, 1] = np.arange(
        elems_per_vessel, elems_per_vessel * no_vessels + 1, elems_per_vessel
    )

    global_elems = np.copy(global_nodes)
    global_elems[:, 0] -= np.arange(0, no_vessels)
    global_elems[:, 1] -= np.arange(1, no_vessels + 1)

    # Gets vasc mesh output
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.no_vessels = no_vessels
    vasc_mesh.Length = Length
    vasc_mesh.vessel_type = vessel_type
    vasc_mesh.global_elems = global_elems
    vasc_mesh.global_nodes = global_nodes

    vasc_mesh.viscoelasticity_pos_vector()

    # Original code
    pos = 0
    IN = 0
    max_pos = global_elems[-1, 1] - no_vessels
    cdv = np.zeros((max_pos, 4))
    Lsolveb = np.zeros((max_pos, 1))
    b0b = np.zeros((max_pos, 1))
    b1b = np.zeros((max_pos, 1))
    for i in range(no_vessels):
        nel = np.arange(2 * global_elems[i, 0] - 1, 2 * global_elems[i, 1])
        IN += nel.size - 2  # Number of internal nodes (used for viscoelasticity)

        posb = 0
        for internal in range(int((nel.size - 2) / 2)):
            cdv[pos, :] = nel[posb : posb + 4]
            Lsolveb[pos, :] = Length[i]

            if vessel_type[i] in [1, 2, 3]:
                b0b[pos, 0] = 400
                b1b[pos, 0] = 100
            else:
                b0b[pos, 0] = 200
                b1b[pos, 0] = 0

            pos += 1
            posb += 2

    cd = np.zeros((1, 4, IN))
    b0 = np.zeros((1, 1, IN))
    b1 = np.zeros((1, 1, IN))
    Lsolve = np.zeros((1, 1, IN))
    Qsolve = np.zeros((1, 1, IN))
    pos = 0
    posb = 1
    for i in range(int(IN / 2)):
        cd[0, :, pos] = cdv[i, :]
        cd[0, :, posb] = cdv[i, :]
        b0[0, 0, pos] = b0b[i]
        b0[0, 0, posb] = b0b[i]
        b1[0, 0, pos] = b1b[i]
        b1[0, 0, posb] = b1b[i]
        Lsolve[0, 0, pos] = Lsolveb[i]
        Lsolve[0, 0, posb] = Lsolveb[i]
        Qsolve[0, 0, pos] = cdv[i, 1]
        Qsolve[0, 0, posb] = cdv[i, 2]
        pos += 2
        posb += 2

    # Checks output
    assert np.all(cd == vasc_mesh.viscoelas_cd)
    assert np.all(b0 == vasc_mesh.viscoelas_b0)
    assert np.all(b1 == vasc_mesh.viscoelas_b1)
    assert np.all(Lsolve == vasc_mesh.viscoelas_Lsolve)
    assert np.all(Qsolve == vasc_mesh.viscoelas_Qsolve)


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
    daughters_v1 = np.array([2, 0, 4, 0, 0])
    daughters_v2 = np.array([3, 0, 5, 0, 0])
    daughters_v3 = np.array([0, 0, 0, 0, 0])

    # Sets up vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.Vessel_Indexes = vessel_indexes
    vasc_mesh.no_v_elem = no_vessel_elem_array
    vasc_mesh.rad_all = radii_array
    vasc_mesh.Length = vessel_lengths
    vasc_mesh.Daughter1 = daughters_v1
    vasc_mesh.Daughter2 = daughters_v2
    vasc_mesh.Daughter3 = daughters_v3

    # Gets the vessel node mesh values
    vasc_mesh.nodal_mesh()
    no_pres_nodes = vasc_mesh.no_pres_node
    no_flow_nodes = vasc_mesh.no_flow_node
    no_ttl_elem = vasc_mesh.no_ttl_elem
    elem_lengths = vasc_mesh.La
    beg_end_nodes = vasc_mesh.global_nodes
    beg_end_elem = vasc_mesh.global_elems
    pres_vec = vasc_mesh.Pvec
    upwind = vasc_mesh.upw
    downwind = vasc_mesh.dnw
    inode = vasc_mesh.inode
    flow_vec = vasc_mesh.Qvec

    # Checks all the shape values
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

    # Sets up the vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.Vessel_Indexes = vessel_indexes
    vasc_mesh.Daughter1 = daughters_v1
    vasc_mesh.Daughter2 = daughters_v2
    vasc_mesh.Daughter3 = daughters_v3

    # Gets values from N_Lagrange function
    vasc_mesh.N_Lagrange()
    parent_vessel_indexes = vasc_mesh.Parents
    daughter_vessel_indexes = vasc_mesh.Daughters
    no_lag_mult = vasc_mesh.no_lagrange_mult
    no_junctions = vasc_mesh.no_junct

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

    # Sets up vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.A0 = elem_area
    vasc_mesh.rho = rho

    # Gets initial wavespeed
    vasc_mesh.Init_Wavespeed(k1=1 / 1e6, k2=1, k3=1 / 1e4)
    c0sq = vasc_mesh.c0sq
    Z0 = vasc_mesh.Z0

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
    global_nodes = np.zeros((no_vessels, 2), dtype=np.intc)
    global_nodes[:, 0] = np.arange(1, no_vessels * elems_per_vessel, elems_per_vessel)
    global_nodes[:, 1] = np.arange(
        elems_per_vessel, elems_per_vessel * no_vessels + 1, elems_per_vessel
    )

    global_elems = np.copy(global_nodes)
    global_elems[:, 0] -= np.arange(0, no_vessels)
    global_elems[:, 1] -= np.arange(1, no_vessels + 1)

    vessel_terminals = np.array([0, 0, 1, 1, 1])

    pres_vec = np.arange(0, global_elems[-1, 1])

    # Sets up the vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.Vessel_Indexes = vessel_indexes
    vasc_mesh.global_nodes = global_nodes
    vasc_mesh.global_elems = global_elems
    vasc_mesh.Terminal = vessel_terminals
    vasc_mesh.Pvec = pres_vec
    vasc_mesh.VB = vessel_terminals
    vasc_mesh.wk_model = 5

    # Gets the Windkessel postion
    vasc_mesh.Windkessel_Position()
    WKvec = vasc_mesh.WKvec
    boundary_condition_cor1 = vasc_mesh.boundary_condition_cor1
    boundary_condition_cor2 = vasc_mesh.boundary_condition_cor2
    boundary_condition_cor3 = vasc_mesh.boundary_condition_cor3
    Iwk = vasc_mesh.Iwk
    Jwk = vasc_mesh.Jwk
    Hwk = vasc_mesh.Hwk
    ila = vasc_mesh.ila
    ilb = vasc_mesh.ilb
    ilc = vasc_mesh.ilc
    ild = vasc_mesh.ild
    ile = vasc_mesh.ile
    ilf = vasc_mesh.ilf
    ilg = vasc_mesh.ilg
    IP = vasc_mesh.IP

    # Tests the Windkessel vector
    size_att = np.sum(vessel_terminals)
    ap_init = max(pres_vec) + 1

    WKvec_true = np.zeros((1, 2, 5 * size_att), dtype=np.intc)

    wkvec_r0 = np.zeros((size_att, 5))
    wkvec_r0[:, 0] = global_nodes[np.nonzero(vessel_terminals), 1] - 1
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

    # Sets up vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.A0 = elem_area
    vasc_mesh.no_ttl_elem = no_elements
    vasc_mesh.La = elem_lengths
    vasc_mesh.inode = inode
    vasc_mesh.Qvec = flow_vec
    vasc_mesh.Pvec = pres_vec
    vasc_mesh.upw = upwind
    vasc_mesh.dnw = downwind

    # Gets new element values
    vasc_mesh.allelem()
    elem_area_rtn = vasc_mesh.A0
    elem_lengths_rtn = vasc_mesh.elem_lengths
    inode1 = vasc_mesh.inode1
    Avec1 = vasc_mesh.nvec
    Qvec1 = vasc_mesh.nvecq
    upwind_rtn = vasc_mesh.upw
    downwind_rtn = vasc_mesh.dnw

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

    # Creates the vascular mesh
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(load_params=False)
    vasc_mesh.Pvec = pres_vec
    vasc_mesh.Daughters = daughter_vessel_indexes
    vasc_mesh.Parents = parent_vessel_indexes
    vasc_mesh.Hwk = pres_max
    vasc_mesh.global_nodes = beg_end_nodes
    vasc_mesh.global_elems = beg_end_elem
    vasc_mesh.no_junct = no_junctions
    vasc_mesh.no_lagrange_mult = no_lag_mult

    # Gets the results
    vasc_mesh.lagrange_multipliers()
    KLM = vasc_mesh.KLM
    ILM = vasc_mesh.ILM
    JLM = vasc_mesh.JLM
    HLM = vasc_mesh.HLM
    FLMvecq = vasc_mesh.fLMvecq
    FLMvecp = vasc_mesh.fLMvecp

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
    JLM_true = JLM_true.reshape(4 * no_junctions) - 1
    assert np.all(JLM - JLM_true == 0)

    HLM_true = np.ones(no_junctions * 2) * (pres_max + 1)
    HLM_true = HLM_true + np.arange(no_junctions * 2)
    assert np.all(HLM == HLM_true)

    FLMvecp_true = np.zeros((2 * no_junctions, 2), dtype=np.intc)
    FLMvecp_true[:, 1] = JLM_true.reshape(2 * no_junctions, 2)[:, 1]
    FLMvecp_true[:, 0] = JLM_true.reshape(2 * no_junctions, 2)[:, 0]
    FLMvecp_true += 1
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
    test_viscoelasticity_pos_vector()
    test_nodal_mesh()
    test_N_Lagrange()
    test_Init_Wavespeed()
    test_Windkessel_Position()
    test_allelem()
    test_lagrange_multipliers()
    print("Testing of Mesh Creation Functions Passed! Phew.")
