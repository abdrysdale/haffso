#! /usr/bin/env python

# Module imports
import numpy as np
from loguru import logger
import scipy.io
from scipy import interpolate

# Class for vasculature mesh
class Vasculature_Mesh:
    """Vasculature Mesh class

    Attributes:
        Daughter1 (ndarray) : A 1D array of integers containing the daughter vessels.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter2 (ndarray) : A 1D array of integers containing any bifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Daughter3 (ndarray) : A 1D array of integers containing any trifurcations.
            Each integer in a column represents the daughter of that particular vessel.
        Length (ndarray) : An N by 1D array of the total length of each vessel, where N is the number of vessels.
        Vessel_Indexes (ndarry) : An N by 1D array of the vessel indexes, where N is the number of vessels.
        elem_lengths (dict) : A dictionary containing the element lengths (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL LENGTHS", where "VESSEL LENGTHS" is an ndarry of element lengths.
        elem_rads (dict) : A dictionary containing the element radius (floats) for each vessel.
            The dictionary has the format "VESSEL INDEX" : "VESSEL RADII", where "VESSEL RADII" is an ndarry of element radii.
        dx (float) : Desired maximum dx in cm.
        t (float) : The running time at each interval.
        dt (float) : Time step in seconds.
        inflow (float) : The inflow pressure.
        LA_pres (float) : The Left Aortic Pressure.
        LV_pres (float) : The Left Ventricle pressure.
    """

    def __init__(
        self,
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads,
        dx,
        t,
        dt,
        inflow,
        LA_pres,
        LV_pres,
    ):
        # Spacial mesh
        self.Daughter1 = Daughter1
        self.Daughter2 = Daughter2
        self.Daughter3 = Daughter3
        self.Length = Length
        self.Vessel_Indexes = Vessel_Indexes
        self.elem_lengths = elem_lengths
        self.elem_rads_dict = elem_rads
        self.dx = dx

        # Boundary conditions
        self.t = t
        self.dt = dt
        self.inflow = inflow
        self.LA_pres = LA_pres
        self.LV_pres = LV_pres


# Creates a spatial mesh
def spatial_mesh(r, L, dx, vessel_ttl_length):
    """Creates a spatial mesh

    Uses interpolation to sample radius at uniformly spaced intervals.

    Args:
        r (dict) : A dictionary of each vessel's (element-wise) radii.
            Where the vessel's key is the vessel index.
        L (dict float) : A dictionary of each vessel's (element-wise) length.
            Where the vessel's key is the vessel index.
        dx (float) : The spatial step in cm.
        vessel_ttl_length (ndarry) : N by 1D float array of the total lengths of each vessel where N is the number of vessels.

    Returns:
        x_uniform (ndarry) : A 1D float array of the uniformly spaced spatial mesh.
        position (list) : A list of the uniformly spaced spatial meshes for each vessel.
            Where each item in the list is a 1D float array of the vessel's spacial mesh.
        rad (list) : A list of the interpolated radii at each point in position.
            Where each item in the list is a 1D float array of the vessel's radii.
        rad_all (list float) : A list of all the radii.
        v (list int) : The number of spacial steps in each vessel.

    Todo:
        * @todo Change function to be 0 indexed @ts.
    """

    logger.debug(
        "spatial_mesh called with arguments:\n"
        f"r ({type(r)}), size:\t {len(r)}\n"
        f"L ({type(L)}), size:\t {len(L)}\n"
        f"dx:\t {dx}\n"
        f"vessel_ttl_length:\t {vessel_ttl_length}\n"
    )
    # Gets the total number of elements in each vessel
    # If the number of elements is odd, add 1 to make even
    el = np.ceil(vessel_ttl_length / dx)
    m = np.mod(el, 2)
    v = el + m

    # make node spacing equidistant
    for t, i in enumerate(L):

        # Converts element wise distance into cumulative distance
        xold = L[i]
        x = np.zeros((np.size(xold, axis=0) + 1))
        x[1:] = np.cumsum(xold)

        # Assigns x_uniform as uniform spacial mesh
        x_uniform = np.arange(
            0,
            x[-1] + np.divide(np.divide(x[-1], v[t - 1]), 2),
            np.divide(x[-1], v[t - 1]),
        )

        # Gets r at x_uniform points from interpolation
        r_array = np.asarray(r[i]).squeeze()
        f = interpolate.PchipInterpolator(x, r_array)
        r_uniform = f(x_uniform)

        if t == 0:
            position = [x_uniform]
            rad = [r_uniform]
            rad_all = [*r_uniform]
        else:
            position.append(x_uniform)
            rad.append(r_uniform)
            rad_all.extend(r_uniform)

    logger.debug(
        "spatial_mesh() finished, returning arguments:\n"
        f"x_uniform \t({type(x_uniform)}), \tsize: {np.shape(x_uniform)}\n"
        f"position \t({type(position)}), \t\tsize: {np.shape(position)}\n"
        f"rad \t\t({type(rad)}), \t\tsize: {np.shape(rad)}\n"
        f"rad_all \t({type(rad)}), \t\tsize: {np.shape(rad_all)}\n"
        f"v \t\t({type(v)}), \tsize: {np.shape(v)}\n"
    )

    return x_uniform, position, rad, rad_all, v


# Creates a nodal mesh
def nodal_mesh(Vessel, no_v_elem, r, L, Daughter1, Daughter2, Daughter3):
    """Creates a nodal mesh

    Args:
        Vessel (array int) : The vessel indexes.
        no_v_elem (array int) : The number of elements for each vessel.
        r (list float) : A list of all the radii.
        L (float) : The total length of each vessel.
        Daughter1 (array int) : The daughter vessels of vessel 1.
        Daughter2 (array int) : The daughter vessels of vessel 2.
        Daughter3 (array int) : The daughter vessels of vessel 3.

    Returns:
        A (array float) : The vessel area at each element.
        npnode (array float) : The number of total elements plus the number of vessels.
        nqnode (array float) : Twice the number of total elements. Number of flow nodes.
        no_ttl_elem (int) : The number of total elements in of the vessels.
        La (array float) : The element lengths of all the vessels.
        gnode (array int) : The start and end nodes for each vessel.
        gelem (array int) : The start and end elements for each vessel.
        Pvec (array int) : A list from zero to the total number of elements.
        upw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction elements.
        dnw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction nodes.
        inode (array int) : A list from zero to the total number of elements omitting the values at vessel junction elements.
        Qvec (array int) : A list from zero to the total number of elements plus the number of vessels.

    Todo:
        * @todo Update function description @ts @el.
        * @todo implement upw and dwn in more of a numpy way.
    """

    logger.debug(
        "nodal_mesh() called with arguments:\n"
        f"Vessel\t({type(Vessel)})\t{Vessel}\n"
        f"no_v_elem\t({type(no_v_elem)})\t{no_v_elem}\n"
        f"r\t({type(r)})\tsize: {len(r)}\n"
        f"L\t({type(L)})\t{L}\n"
        f"Daughter1\t({type(Daughter1)})\t{Daughter1}\n"
        f"Daughter2\t({type(Daughter2)})\t{Daughter2}\n"
        f"Daughter3\t({type(Daughter3)})\t{Daughter3}\n"
    )
    no_vessels = np.size(Vessel)
    no_ttl_elem = int(np.sum(no_v_elem))
    npnode = int(no_ttl_elem + no_vessels)
    nqnode = int(np.multiply(2, no_ttl_elem))

    # Vessel area
    A = np.multiply(np.pi, np.square(r))

    # Gets the spacial step for each vessel
    Length = np.divide(L, no_v_elem)

    # Gets the start and end element (and node) index for each vessel
    gnode = np.zeros([no_vessels, 2], dtype=np.intc)
    gelem = np.zeros([no_vessels, 2], dtype=np.intc)
    k = 0
    j = 0
    Vnodes = np.add(no_v_elem, 1)
    for i in range(0, no_vessels):
        gnode[i, 0] = k + 1
        gnode[i, 1] = k + Vnodes[i]
        gelem[i, 0] = j + 1
        gelem[i, 1] = j + no_v_elem[i]
        k = k + Vnodes[i]
        j = j + no_v_elem[i]
    # # Gets the start and end element for each vessel
    # gelem[:, 1] = np.cumsum(no_v_elem) - 1
    # gelem[1:, 0] = np.cumsum(no_v_elem)[:-1]

    # # Gets the start and end nodes for each vessel
    # gnode[:, 1] = np.cumsum(no_v_elem + 1)
    # gnode[:, 0] = gnode[:, 1] - no_v_elem.T
    # gnode = gnode - 1

    # Pvec = np.arange(npnode)
    # Pvec = np.array(Pvec, ndmin=2).T
    Pvec = np.zeros([npnode, 1])
    upw = np.zeros([npnode, 1])
    dnw = np.zeros([npnode, 1])
    Qvec = np.arange(0, nqnode).T

    # Initialise vector for first vessel
    nodes = np.arange(gnode[0, 0] - 1, gnode[0, 1])
    nel = np.arange(gelem[0, 0] - 1, gelem[0, 1])
    d = np.array([Daughter1.squeeze(), Daughter2.squeeze(), Daughter3.squeeze()]).T

    # Creates the upw and dnw arrays @todo implement this in a more numpy/python way.
    for V in range(1, np.size(Vessel) + 1):
        a = Daughter1 == V
        b = Daughter2 == V
        c = Daughter3 == V
        e = np.asarray(a) | np.asarray(b) | np.asarray(c)
        Parent = np.array(e).squeeze().T

        s = d[
            Parent,
        ]

        if Parent.any() == False and V == 1:
            Pvec[gnode[0, 0] - 1 : gnode[0, 1], 0] = nodes
            nel1 = list(nel)
            nel1.insert(0, nel[0])
            nel2 = list(nel)
            nel2.append(nel[-1])
            upw[gnode[0, 0] - 1 : gnode[0, 1], 0] = np.array(nel1)
            dnw[gnode[0, 0] - 1 : gnode[0, 1], 0] = np.array(nel2)
        else:
            nodes = range(int(nodes[-1] + 1), int(nodes[-1] + 1 + Vnodes[V - 1]))
            Pvec[gnode[V - 1, 0] - 1 : gnode[V - 1, 1], 0] = nodes
            nel = range(int(nel[-1] + 1), int(nel[-1] + Vnodes[V - 1]))
            nel1 = list(nel)
            nel1.insert(0, nel[0])
            nel2 = list(nel)
            nel2.append(nel[-1])
            upw[gnode[V - 1, 0] - 1 : gnode[V - 1, 1], 0] = np.array(nel1)
            dnw[gnode[V - 1, 0] - 1 : gnode[V - 1, 1], 0] = np.array(nel2)

    # Finds first pressure node of each element
    # Creates an ordered list of elements, skipping the junctions
    inode = np.zeros([int(no_ttl_elem), 1])
    p = 1
    for o in range(0, int(no_ttl_elem)):
        inode[o] = p
        p = p + 1
        if any(gelem[:, 1] - 1 == o):
            p = p + 1

    La = np.zeros([int(no_ttl_elem), 1])
    for i in range(0, no_vessels):
        La[gelem[i, 0] - 1 : gelem[i, 1], 0] = Length[i]

    inode = inode.astype(int)
    gnode = gnode.astype(int)
    gelem = gelem.astype(int)
    upw = upw.astype(int)
    dnw = dnw.astype(int)

    logger.debug(
        "nodal_mesh() finished, returning:\n"
        f"A:\t({type(A)})\tshape {np.shape(A)}\n"
        f"npnode:\t({type(npnode)})\t\tvalue {npnode}\n"
        f"nqnode:\t({type(nqnode)})\t\tvalue {nqnode}\n"
        f"no_ttl_elem:\t({type(no_ttl_elem)})\tvalue {no_ttl_elem}\n"
        f"La:\t({type(La)})\tshape {np.shape(La)}\n"
        f"gnode:\t({type(gnode)})\tshape {np.shape(gnode)}\n"
        f"gelem:\t({type(gelem)})\tshape {np.shape(gelem)}\n"
        f"Pvec:\t({type(Pvec)})\tshape {np.shape(Pvec)}\n"
        f"upw:\t({type(upw)})\tshape {np.shape(upw)}\n"
        f"dnw:\t({type(dnw)})\tshape {np.shape(dnw)}\n"
        f"inode:\t({type(inode)})\tshape {np.shape(inode)}\n"
        f"Qvec:\t({type(Qvec)})\tshape {np.shape(Qvec)}\n"
    )

    return A, npnode, nqnode, no_ttl_elem, La, gnode, gelem, Pvec, upw, dnw, inode, Qvec


def N_Lagrange(Daughter1, Daughter2, Daughter3, vessel_indexes):
    """Calculates the number of Lagrange multipliers within the system.

    Args:
        Daughter1 (array int) : The daughter vessels of vessel 1.
        Daughter2 (array int) : The daughter vessels of vessel 2.
        Daughter3 (array int) : The daughter vessels of vessel 3.
        vessel_indexes (array int) : The vessel indexes.

    Returns:

        Par (array int) : The parent vessel indexes.
        Dau (array int) : The daughter vessel indexes.
        nlag (int) : Number of Lagrange multipliers.
        njunction (int) : The number of junctions.

    Todo:
        * @todo Update parameter descriptions.
    """
    nlag = 0

    d = np.array([Daughter1.squeeze(), Daughter2.squeeze(), Daughter3.squeeze()]).T
    da = d > 0
    da = da[:, 0] + da[:, 1] + da[:, 2]
    TP = np.zeros(da.shape[0])

    for i in range(0, da.shape[0]):
        if da[i] == True:
            TP[i] = i + 1
    TP = TP[TP > 0]
    Parents = vessel_indexes[da]
    Daught = d[da, :]
    Junct, Indices = np.unique(Daught, axis=0, return_index=True)
    njunction = Junct.shape[0]
    ch = np.array([1, 1, 1], int)
    Par = np.zeros(Junct.shape)
    Dau = np.zeros(Junct.shape)

    for i in range(0, njunction):
        Par[i, 0] = TP[Indices[i]]
        Dau[i, :] = Junct[i, :]
        nlag = nlag + np.sum(ch[Dau[i, :] > 0])
    return Par, Dau, nlag, njunction


def Init_Wavespeed(A0, rho, k1=20, k2=-22.5, k3=86.5):
    """Initialises wave speed

    Args:
        A0 (array float) : The area of each element.
        rho (float) : Blood density.
        k1 (float, optional) : Literature values. Defaults to 20.
        k2 (float, optional) : Literature values. Defaults to -22.5
        k3 (float, optional) : Literature values. Defaults to 86.5

    Returns:

        c0sq (array float) : Reference wave speed squared.
        Z0 (array float) : Characteristic impedance at rest state (P - P0 - P_ext).

    Todo:
        * @todo Add a more detailed function description. @ts @el

    """
    r0 = np.sqrt(np.divide(A0, np.pi))

    # c0sq = 2/(3*rho) * (k1 * exp(k2*r0) * 1e6 + k3 * 1e4)
    c0sq = np.multiply(
        np.divide(2, np.multiply(3, rho)),
        (
            np.multiply(np.multiply(k1, 1e6), np.exp(np.multiply(k2, r0)))
            + np.multiply(k3, 1e4)
        ),
    )

    # Z0 = rho * sqrt(c0sq)/A0
    Z0 = np.multiply(rho, np.divide(np.sqrt(c0sq), A0))

    return c0sq, Z0


def temporal_mesh(dt, t, inflow, LA_pres, LV_pres):
    """Creates a time uniform mesh from original data via interpolation

    Args:
        dt (float) : Time step (s).
        t (array float) : An array of the incremental total times.
        inflow (array float) : The original inflow pressures.
        LA_pres (array float) : The original left aortic pressures.
        LV_pres (array float) : The original left ventricle pressures.

    Returns:
        dt (float) : Time step (s)
        t (array float) : The original array of the incremental total times.
        k (list) : Constants (floats) for second order backward difference in time.
        inflow_interpolated (array float) : The interpolated inflow pressures with uniform time steps.
        LA_pres_interpolated (array float) : The interpolated left aortic pressures with uniform time steps.
        LV_pres_interpolated (array float) : The interpolated left ventricle pressures with uniform time steps.
    """

    logger.debug(
        "temporal_mesh() called with arguments:\n"
        f"dt:\t\t({type(dt)})\t{dt}\n"
        f"t:\t\t({type(t)})\tshape: {np.shape(t)}\n"
        f"inflow:\t({type(inflow)})\tshape: {np.shape(inflow)}\n"
        f"LA_pres:\t({type(LA_pres)})\tshape: {np.shape(LA_pres)}\n"
        f"LV_pres:\t({type(LV_pres)})\tshape: {np.shape(LV_pres)}\n"
    )

    f_inflow = interpolate.PchipInterpolator(t, inflow)
    f_LA_pres = interpolate.PchipInterpolator(t, LA_pres)
    f_lv_press = interpolate.PchipInterpolator(t, LV_pres)

    t_new = np.arange(0, t[-1] + dt, dt)
    inflow_interpolated = f_inflow(t_new)
    LA_pres_interpolated = f_LA_pres(t_new)
    LV_pres_interpolated = f_lv_press(t_new)
    k = [3 / dt / 2, -2 / dt, 1 / dt / 2]

    logger.debug(
        "temporal_mesh() finished, returning:\n"
        f"dt:\t\t\t({type(dt)})\t\t{dt}\n"
        f"t_new:\t\t\t({type(t_new)})\tshape: {np.shape(t_new)}\n"
        f"k:\t\t\t({type(k)})\t\tshape: {np.shape(k)}\n"
        f"inflow_interpolated:\t({type(inflow_interpolated)})\tshape: {np.shape(inflow_interpolated)}\n"
        f"LA_pres_interpolated:\t({type(LA_pres_interpolated)})\tshape: {np.shape(LA_pres_interpolated)}\n"
        f"LV_pres_interpolated:\t({type(LV_pres_interpolated)})\tshape: {np.shape(LV_pres_interpolated)}\n"
    )

    return dt, t_new, k, inflow_interpolated, LA_pres_interpolated, LV_pres_interpolated


def Windkessel_Position(Vessel, gnode, gelem, VB, Pvec, R1, R2, R3, C1, C2, Terminal):
    """Returns the position for the Windkessel models.

    Args:
        Vessel (array int) : The vessel indexes.
        gnode (array int) : The start and end nodes for each vessel.
        gelem (array int) : The start and end elements for each vessel.
        VB (array int) : Index of the terminal. @todo Is this the same  as Terminal?
        Pvec (array int) : A list from zero to the total number of elements.
        R1 (array float) : Artery resistance.
        R2 (array float) : Capillary resistance.
        R3 (array float) : Vein resistance.
        C1 (array float) : Artery compliance.
        C2 (array float) : Vein compliance.
        Terminal (array int) : Index of the terminal.

    Returns:

        WKvec (array float) : The Windkessel node positions.
        R1 (array float) : Artery resistance.
        R2 (array float) : Capillary resistance.
        R3 (array float) : Vein resistance.
        C1 (array float) : Artery compliance.
        C2 (array float) : Vein compliance.
        boundary_condition_cor1 (array int) : A vectorisation parameter
        boundary_condition_cor2 (array int) : A vectorisation parameter
        boundary_condition_cor3 (array int) : A vectorisation parameter
        Iwk (array int) : A vectorisation parameter
        Jwk (array int) : A vectorisation parameter
        Hwk (array int) : A vectorisation parameter
        ila (list) : A vectorisation parameter
        ilb (list) : A vectorisation parameter
        ilc (list) : A vectorisation parameter
        ild (list) : A vectorisation parameter
        ile (list) : A vectorisation parameter
        ilf (list) : A vectorisation parameter
        ilg (list) : A vectorisation parameter
        IP (array int) : A vectorisation parameter

    """
    VB_attached = Terminal == 1
    VB_notattached = Terminal == 0
    size_att = np.count_nonzero(VB_attached)

    res = [i for i, val in enumerate(VB_attached) if val]

    ap = int(max(Pvec) + 1)
    mp = 0
    WKvec = np.zeros((1, 2, (size_att) * 5), int)
    boundary_condition_cor1 = np.zeros((1, 1, (size_att)), int)
    boundary_condition_cor2 = np.zeros((1, 1, (size_att)), int)
    boundary_condition_cor3 = np.zeros((1, 1, (size_att)), int)
    IP = np.zeros(((size_att), 2), int)

    for i in range(0, (size_att)):
        WKvec[0, :, mp] = [gnode[res[i], 1] - 1, ap]
        WKvec[0, :, mp + 1] = [ap, ap + 2]
        WKvec[0, :, mp + 2] = [ap + 2, ap + 4]
        WKvec[0, :, mp + 3] = [ap, ap + 1]
        WKvec[0, :, mp + 4] = [ap + 2, ap + 3]
        boundary_condition_cor1[0, :, i] = [ap + 1]
        boundary_condition_cor2[0, :, i] = [ap + 3]
        boundary_condition_cor3[0, :, i] = [ap + 4]
        IP[i, 0] = ap
        IP[i, 1] = ap + 2
        ap = ap + 5
        mp = mp + 5

    ila = [*range(0, np.size(WKvec, 2), 1)]
    ilb = [*range(0, np.size(WKvec, 2), 5)]
    ilc = [*range(1, np.size(WKvec, 2), 5)]
    ild = [*range(2, np.size(WKvec, 2), 5)]
    ile = [*range(3, np.size(WKvec, 2), 5)]
    ilf = [*range(4, np.size(WKvec, 2), 5)]
    ilg = [*range(0, int(np.size(WKvec, 2) / 5), 1)]

    Iwk = np.zeros((4, 1, np.size(ila)), int)
    Jwk = np.zeros((4, 1, np.size(ila)), int)
    Hwk = np.zeros((2, 1, np.size(ila)), int)

    Iwk[:, :, ila] = [
        [WKvec[0, 0, ila]],
        [WKvec[0, 1, ila]],
        [WKvec[0, 0, ila]],
        [WKvec[0, 1, ila]],
    ]
    Jwk[:, :, ila] = [
        [WKvec[0, 0, ila]],
        [WKvec[0, 0, ila]],
        [WKvec[0, 1, ila]],
        [WKvec[0, 1, ila]],
    ]
    Hwk[:, :, ila] = [[WKvec[0, 0, ila]], [WKvec[0, 1, ila]]]

    return (
        WKvec,
        R1,
        R2,
        R3,
        C1,
        C2,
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
    )


def allelem(A0, no_ttl_elem, L, inode, Qvec, Pvec, upw, dnw):
    """Converts variables into the correct format for vectorisation.

    Args:

        A0 (array float) : The area of each element.
        no_ttl_elem (int) : The number of total elements in all of the vessels.
        L (array float) : An array of each vessel's (element-wise) length.
        inode (array int) : A list from zero to the total number of elements omitting the values at vessel junction elements.
        Qvec (array int) : A list from zero to twice the total number of elements.
        Pvec (array int) : A list from zero to the total number of elements plus the number of vessels.
        upw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction elements.
        dnw (array int) : A list from zero to the total number of elements with duplicated values at vessel junction nodes.

    Returns:

        A (array float) : The area of each element.
        Le (array float) : An array of each vessel's (element-wise) length.
        inode1 (array int) : A list from zero to the total number of elements omitting the values at vessel junction elements.
        Avec1 (array int) : A list from zero to the total number of elements, missing values at vessel junctions.
        Qvec1 (array int) : An array containing a list up to twice the number of elements. Odd numbers in one row and even in another.
        upwind (array int) : An array containing a list from -1 to the number of elements in one row and incremented by 1 in another row.
        downwind (array int) : An array containing a list from 0 to the number of elements in one row and incremented by 1 in another row.
    """

    logger.debug(
            "allelem called with variable values (shapes) :\n"
            f"A0:\t\t{A0.shape}\n"
            f"no_ttl_elem:\t{no_ttl_elem}\n"
            f"L:\t\t{L.shape}\n"
            f"inode:\t\t{inode.shape}\n"
            f"Qvec:\t\t{Qvec.shape}\n"
            f"Pvec:\t\t{Pvec.shape}\n"
            f"upw:\t\t{upw.shape}\n"
            f"dnw:\t\t{dnw.shape}\n"
    )

    no_ttl_elem = int(no_ttl_elem)
    Le = np.zeros((1, 1, no_ttl_elem), float)
    inode1 = np.zeros((1, 1, no_ttl_elem), int)
    upwind = np.zeros((1, 2, no_ttl_elem), int)
    downwind = np.zeros((1, 2, no_ttl_elem), int)
    Qvec1 = np.zeros((1, 2, no_ttl_elem), int)
    Avec1 = np.zeros((1, 2, no_ttl_elem), int)

    k = [0, 1]
    for i in range(0, no_ttl_elem):
        Le[0, 0, i] = L[i]
        inode1[0, 0, i] = inode[i] - 1
        upwind[0, :, i] = [upw[inode[i]] - 1, upw[inode[i]]]
        downwind[0, :, i] = [dnw[inode[i]] - 1, dnw[inode[i]]]
        Qvec1[0, :, i] = k
        k = np.add(k, 2)

    P1 = Pvec[inode1]
    P2 = Pvec[inode1] + 1
    Avec1[0, 0, :] = P1[0, 0, :, 0]
    Avec1[0, 1, :] = P2[0, 0, :, 0]

    A = A0[Avec1]

    return A, Le, inode1, Avec1, Qvec1, upwind, downwind


def lagrange_multipliers(Pvec, Dau, Par, maxPvec, gnode, gelem, nojunct, nolag):
    """Calculates the Lagrange multipliers of the system.

    Args:
        Pvec (array int) : A list from zero to the total number of elements.
        Dau (array int) : The daughter vessel indexes.
        Par (array int) : The parent vessel indexes.
        maxPvec (int) : @todo what is this variable?
        gnode (array int) : The start and end nodes for each vessel.
        gelem (array int) : The start and end elements for each vessel.
        njunction (int) : The number of junctions.
        nlag (int) : The number of Lagrange multipliers.

    Returns:
        KLM (array int) : A vectorisation parameter.
        ILM (array int) : A vectorisation parameter.
        JLM (array int) : A vectorisation parameter.
        HLM (array int) : A vectorisation parameter.
        FLMvecq (array int) : A vectorisation parameter.
        FLMvecp (array int) : A vectorisation parameter.

    Todo:
        * @todo Update parameter descriptions. @tl @eh

    """

    d = Dau[:, 0] > 0
    Dau = Dau[d, :]
    p = Par[:, 0] > 0
    Par = Par[p, :]
    j = 0
    k = maxPvec + 1
    l = 0
    KLM = []
    ILM = []
    JLM = []
    HLM = []
    FLMvecq = []
    FLMvecp = []
    Dau = np.array(Dau, int)
    Par = np.array(Par, int)

    for i in range(0, nojunct):
        no_c = [n for n, val in enumerate(Dau[i, :]) if val]

        if np.size(no_c) == 2:
            no_p = [m for m, val in enumerate(Par[i, :]) if val]

            if np.size(no_p) == 1:
                d = gelem[Dau[i, [0, 1]] - 1, 0]
                par = gelem[Par[i, 0] - 1, 1]
                idx = [
                    gnode[Par[i, 0] - 1, 1],
                    gnode[Dau[i, 0] - 1, 0],
                    gnode[Dau[i, 1] - 1, 0],
                ]
                idy = [par * 2, d[0] * 2 - 1, d[1] * 2 - 1]

                KLM.append([1, -1, 1, -1])
                ILM.append([k, k, k + 1, k + 1])
                JLM.append([idx[0], idx[1], idx[0], idx[2]])

                HLM.append([k, k + 1])
                FLMvecq.append([idy[0], idy[1]])
                FLMvecq.append([idy[0], idy[2]])

                FLMvecp.append([idx[0], idx[1]])
                FLMvecp.append([idx[0], idx[2]])

                j = j + 4
                k = k + 2
                l = l + 2
            else:
                logger.error(
                    f"Excepted np.size(no_p) to be 1, instead got {np.size(no_p)}"
                )
                raise Exception("Size of no_p must be 1.")

        else:
            logger.error(f"Expected np.size(no_c) to be 2, instead got {np.size(no_c)}")
            raise Exception("Size of no_c must be 2.")

    KLM = np.array(KLM).flatten()
    ILM = np.array(ILM).flatten()
    JLM = np.array(JLM).flatten()
    HLM = np.array(HLM).flatten()
    FLMvecq = np.array(FLMvecq)
    FLMvecp = np.array(FLMvecp)

    return KLM, ILM, JLM, HLM, FLMvecq, FLMvecp
