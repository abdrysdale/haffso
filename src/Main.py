#! /usr/bin/env python
"""Main FFR code"""

# Python imports
import os
import sys
import time

# Module imports
import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.linalg
from loguru import logger
import toml

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Mesh_Creation_Functions as MCF
from src import Parameter_Estimations
from src import Solver_Files

# Class for vasculature mesh
class Vasculature_Mesh:
    """Vasculature Mesh class

    Args:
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
        inletp (float) : The Left Aortic Pressure.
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
        inletp,
        LV_pres,
    ):
        # Spacial mesh
        self.Daughter1 = Daughter1
        self.Daughter2 = Daughter2
        self.Daughter3 = Daughter3
        self.Length = Length
        self.Vessel_Indexes = Vessel_Indexes
        self.elem_lengths = elem_lengths
        self.elem_rads = elem_rads
        self.dx = dx

        # Boundary conditions
        self.t = t
        self.dt = dt
        self.inflow = inflow
        self.inletp = inletp
        self.LV_pres = LV_pres


# Class for model parameters
class Model_Parameters:
    """Model parameters

    Args:
        rho (float) : Blood density.
        mu (float) : Blood dynamic viscosity.
        xi (float) : Friction coefficient.
        max_cycle (int) : max number of cardiac cycles.
        ncycle (int) : number of cardiac cycles.
        tol (float) : convergence tolerance.
    """

    def __init__(
        self,
        rho,
        mu,
        xi,
        max_cycle,
        ncycle,
        tol,
    ):
        self.rho = rho
        self.mu = mu
        self.xi = xi
        self.max_cycle = max_cycle
        self.ncycle = ncycle
        self.tol = tol


# test loading matlab files
def load_mat_input(matinput_file="data/MatInput.mat"):
    """Loads vessels from a Matlab file.

    Loads the vessel connection information, vessel lengths, vessel indexes, element lengths and radii.
    Consider representing the following structure:
        - Vessel 1 bifurcates into vessels 2 and 3.
        - Vessel 2 leads solely into vessel 4.
        - Vessel 3 trifurcates into vessels 5, 6 and 7.
        - Vessels 4, 5, and 6 all terminate.
        - Vessel 7 leads solely into vessel 8.
    This would be represented by the following:
        - Vessel    = [1, 2, 3, 4, 5, 6, 7, 8]
        - Daughter1 = [2, 4, 5, 0, 0, 0, 8, 0]
        - Daughter2 = [3, 0, 6, 0, 0, 0, 0, 0]
        - Daughter3 = [0, 0, 7, 0, 0, 0, 0, 0]

    That is, the daughters of Vessel[i] are Daughter1[i], Daughter2[i] and Daughter3[i].
    Currently only a maximum of 3 daughter vessels are supported.
    Daughter1 is read first, so Daughter's 2 and 3 must only be used for bi- and trifurcations respectively.

    Args:

        matinput_file (str, optional) : The filename for the matlab file. Defaults to 'data/MatInput.mat'.

    Returns:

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
    """

    mat = scipy.io.loadmat(matinput_file)

    Daughter1 = mat["Daughter1"]
    Daughter2 = mat["Daughter2"]
    Daughter3 = mat["Daughter3"]

    Length = np.divide(mat["Length"], 10)

    Vessel_Indexes = mat["Vessel"]

    elem_lengths = {
        "1": mat["l1"],
        "2": mat["l2"],
        "3": mat["l3"],
        "4": mat["l4"],
        "5": mat["l5"],
    }
    elem_lengths = {key: elem_lengths[key] / 10 for key in elem_lengths.keys()}
    elem_rads = {
        "1": mat["r1"],
        "2": mat["r2"],
        "3": mat["r3"],
        "4": mat["r4"],
        "5": mat["r5"],
    }

    logger.debug(
        f"{matinput_file} loaded with the following parameters:\n"
        f"Daughter1:\n{Daughter1}\n"
        f"Daughter2:\n{Daughter2}\n"
        f"Daughter3:\n{Daughter3}\n"
        f"Length:\n{Length}\n"
        f"Vessel_Indexes:\n{Vessel_Indexes}\n"
        f"elem_lengths shape:\t{len(elem_lengths)}\n"
        f"elem_rads shape:\t{len(elem_rads)}\n"
    )

    return (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads,
    )


def User_Variables(filename="data/user_variables.toml"):
    """Loads in user variables.

    Loads in general variables related to properties of the solver and blood.

    Args:
        filename (str, optional) : Relative path to TOML file for user variables.

    Returns:
        dx (float) : Desired maximum dx in cm.
        dt (float) : Time step in seconds.
        rho (float) : Blood density.
        mu (float) : Blood dynamic viscosity.
        xi (float) : Friction coefficient.
        max_cycle (int) : max number of cardiac cycles.
        ncycle (int) : number of cardiac cycles.
        tol (float) : convergence tolerance.
    """

    data = toml.load(filename)

    dx = data["dx"]
    dt = data["dt"]
    rho = data["rho"]
    mu = data["mu"]
    xi = data["xi"]
    max_cycle = data["max_cycle"]
    ncycle = data["ncycle"]
    tol = data["tol"]

    logger.debug(
        f"Loaded the following variables from {filename}:\n"
        f"dx:\t\t{dx}\n"
        f"dt:\t\t{dt}\n"
        f"rho:\t\t{rho}\n"
        f"mu:\t\t{mu}\n"
        f"xi:\t\t{xi}\n"
        f"max_cycle:\t{max_cycle}\n"
        f"ncycle:\t\t{ncycle}\n"
        f"tol:\t\t{tol}\n"
    )

    return dx, dt, rho, mu, xi, max_cycle, ncycle, tol


def input_parameters(filename="data/Input_Variables.mat"):
    """Loads input parameters from a matlab file.

    Loads in dt, total time at each interval, inflow pressures, left aortic pressures, left ventricle pressure.

    Args:
        filename (str, optional) : Path to the input variables matlab file.

    Returns:
        dt (float) : The time interval step size.
        time (float) : The running time at each interval.
        inflow (float) : The inflow pressure.
        inletp (float) : The Left Aortic Pressure.
        LV_pres (float) : The Left Ventricle pressure.
    """

    mat = scipy.io.loadmat(filename)

    inletp = mat["Aortic_Pressure_L"].squeeze()
    inflow = mat["Flow_LCA"].squeeze()
    LV_pres = mat["LV_Pressure"].squeeze()
    LV_pres = LV_pres * 5 / 6
    time = mat["t"].squeeze()
    dt = mat["dt"].squeeze()

    logger.debug(
        f"Loaded the following input parameters from {filename}\n"
        f"dt:\t\t{dt}\n"
        "---Shapes---\n"
        f"time:\t\t{time.shape}\n"
        f"inflow:\t\t{inflow.shape}\n"
        f"inletp \t\t{inletp.shape}\n"
        f"LV_pres:\t{LV_pres.shape}\n"
    )

    return dt, time, inflow, inletp, LV_pres


def setup(
    vasc_mesh,
    model_params,
):
    """Sets up the network for the solver

    Args:
        vasc_mesh (obj) : An object containing vasculature mesh parameters.
        model_params (obj) : An object containing model parameters.

    Returns:
    """

    # Assigns parameters
    # This is temporary until functions are incorporated into the class
    Daughter1 = vasc_mesh.Daughter1
    Daughter2 = vasc_mesh.Daughter2
    Daughter3 = vasc_mesh.Daughter3
    Length = vasc_mesh.Length
    Vessel = vasc_mesh.Vessel_Indexes
    L = vasc_mesh.elem_lengths
    r = vasc_mesh.elem_rads
    dx = vasc_mesh.dx
    dt = vasc_mesh.dt
    t = vasc_mesh.t
    inflow = vasc_mesh.inflow
    inletp = vasc_mesh.inletp
    LV_pres = vasc_mesh.LV_pres

    rho = model_params.rho
    mu = model_params.mu
    xi = model_params.xi
    max_cycle = model_params.max_cycle
    ncycle = model_params.ncycle
    tol = model_params.tol

    # Redefines inflow, inletp and LV_pres with uniform time steps
    dt, t, k, inflow, inletp, LV_pres = MCF.temporal_mesh(
        dt, t, inflow, inletp, LV_pres
    )

    # Gets x and radius with uniform spacial steps.
    xnew, xnewb, rad, rad_all, Vnelem = MCF.spatial_mesh(r, L, dx, Length)

    # Gets a nodal mesh.
    rad_all = np.divide(rad_all, 10)
    (
        A0,
        npnode,
        nqnode,
        nelem,
        La,
        gnode,
        gelem,
        Pvec,
        upw,
        dnw,
        inode,
        Qvec,
    ) = MCF.nodal_mesh(Vessel, Vnelem, rad_all, Length, Daughter1, Daughter2, Daughter3)

    # Gets the indexes for the parent and daughter vessels along with junction indexes
    Par, Dau, nlag, njunction = MCF.N_Lagrange(Daughter1, Daughter2, Daughter3, Vessel)
    artc = range(int(gnode[0, 0] - 1), int(gnode[-1, -1]))

    # Sets the initial wave speed for each element.
    c0sq, Z0 = MCF.Init_Wavespeed(A0, rho)

    # Gets the flow distribution parameters.
    ratio, Terminal, VB, R1, R2, R3, C1, C2 = Parameter_Estimations.flow_distribution(
        Par,
        Dau,
        gnode,
        A0,
        Vessel,
        Daughter1,
        Daughter2,
        Daughter3,
        njunction,
        inflow,
        rho,
    )

    # Gets the position of the Windkessel models.
    (
        WKvec,
        R1,
        R2,
        R3,
        C1,
        C2,
        bc_cor1,
        bc_cor2,
        bc_cor3,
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
    ) = MCF.Windkessel_Position(
        Vessel, gnode, gelem, VB, Pvec, R1, R2, R3, C1, C2, Terminal
    )

    # Vectorisation
    A0, L, inode1, nvec, nvecq, upw, dnw = MCF.allelem(
        A0, nelem, La, inode, Qvec, Pvec, upw, dnw
    )

    # Calculates beta and R0
    R0 = np.sqrt(A0 / np.pi)
    beta = 4 / 3 * np.sqrt(np.pi) * (R0 * (2e7 * np.exp(-22.53 * R0) + 8.65e5))

    # Vectorisation
    # 1D Blood Flow
    i = [*range(0, nelem, 1)]
    I = np.zeros((4, 1, np.size(i)), int)
    J = np.zeros((4, 1, np.size(i)), int)
    H = np.zeros((2, 1, np.size(i)), int)
    I[:, :, i] = [[nvec[0, 0, i]], [nvec[0, 1, :]], [nvec[0, 0, :]], [nvec[0, 1, :]]]
    J[:, :, i] = [[nvec[0, 0, i]], [nvec[0, 0, :]], [nvec[0, 1, :]], [nvec[0, 1, :]]]
    H[:, :, i] = [[nvec[0, 0, :]], [nvec[0, 1, :]]]
    # R1 Elements
    Kwk = np.zeros((4, 1, np.max(ilf) + 1))
    Kwk[0, 0, ilb] = np.divide(1, R1[ilg])
    Kwk[1, 0, ilb] = -np.divide(1, R1[ilg])
    Kwk[2, 0, ilb] = -np.divide(1, R1[ilg])
    Kwk[3, 0, ilb] = np.divide(1, R1[ilg])
    # R2 Elements
    Kwk[0, 0, ilc] = np.divide(1, R2[ilg])
    Kwk[1, 0, ilc] = -np.divide(1, R2[ilg])
    Kwk[2, 0, ilc] = -np.divide(1, R2[ilg])
    Kwk[3, 0, ilc] = np.divide(1, R2[ilg])
    # R3 Elements
    Kwk[0, 0, ild] = np.divide(1, R3[ilg])
    Kwk[1, 0, ild] = -np.divide(1, R3[ilg])
    Kwk[2, 0, ild] = -np.divide(1, R3[ilg])
    Kwk[3, 0, ild] = np.divide(1, R3[ilg])
    # C1 Elements
    Kwk[0, 0, ile] = np.multiply(k[0], C1[ilg])
    Kwk[1, 0, ile] = -np.multiply(k[0], C1[ilg])
    Kwk[2, 0, ile] = -np.multiply(k[0], C1[ilg])
    Kwk[3, 0, ile] = np.multiply(k[0], C1[ilg])
    # C2 Elements
    Kwk[0, 0, ilf] = np.multiply(k[0], C2[ilg])
    Kwk[1, 0, ilf] = -np.multiply(k[0], C2[ilg])
    Kwk[2, 0, ilf] = -np.multiply(k[0], C2[ilg])
    Kwk[3, 0, ilf] = np.multiply(k[0], C2[ilg])

    KLM, ILM, JLM, HLM, fLMvecq, fLMveca = MCF.lagrange_multipliers(
        Pvec, Dau, Par, int(np.max(Hwk)), gnode, gelem, njunction, nlag
    )
    JLM = np.subtract(JLM, 1)

    ii = np.size(ilg)
    np.reshape(C1, (1, 1, ii))
    np.reshape(C2, (1, 1, ii))

    # Boundary and Initial Conditions
    # @todo remove hard coding
    p0arterys = 80 * 1333.22
    p0veins = 5 * 1333.22
    p0arteryp = 11 * 1333.22
    p0veinp = 10 * 1333.22
    p0hepven = 8.5 * 1333.22

    bcw = np.sort(
        np.concatenate(([0], bc_cor1.flatten(), bc_cor2.flatten(), bc_cor3.flatten()))
    )

    pn = np.array(range(0, np.max(WKvec) + nlag + 1))
    pn = np.delete(pn, bcw, 0)

    pp = np.zeros((np.shape(IP)[0], 2), int)

    for j in range(0, np.size(R1)):
        K = np.array(
            [
                [1 / R1[j], -1 / R1[j], 0, 0],
                [-1 / R1[j], 1 / R1[j] + 1 / R2[j], -1 / R2[j], 0],
                [0, -1 / R2[j], 1 / R2[j] + 1 / R3[j], -1 / R3[j]],
                [0, 0, -1 / R3[j], 1 / R3[j]],
            ]
        )
        f = np.array([[0], [0], [0], [0]])
        f = f - np.matmul(K[:, [0, 3]], [[p0arterys], [p0veins]])
        f = np.delete(f, [0, 3], 0)
        K = np.delete(K, [0, 3], 0)
        K = np.delete(K, [0, 3], 1)
        pp1 = np.linalg.solve(K, f)
        pp[j, 0] = pp1[0]
        pp[j, 1] = pp1[1]

    #%% Initialisation
    P = p0arterys * np.zeros((np.max(ILM) + 1, 1))
    P[artc] = p0arterys
    P[bc_cor1.flatten()] = 0
    P[bc_cor2.flatten()] = 0
    P[bc_cor3.flatten()] = p0veins
    P[IP, 0] = pp
    p0 = P
    p_icycle = P
    pext = p0 * 0

    P = P
    Pm1 = P
    Pm2 = P

    Q = np.zeros((int(Qvec[-1]) + 1, 1))
    Qm1 = Q
    Qm2 = Q
    qext = np.zeros((np.max(ILM) + 1, 1))

    Qwk = np.zeros((np.size(WKvec, 2) * 2, 1))
    Qwkm1 = Qwk
    Qwkm2 = Qwkm1

    #%% inital Area and Compliance
    A = (
        np.add(
            np.multiply(
                A0, np.divide(((P.flatten()[nvec] - p0.flatten()[nvec])), beta)
            ),
            np.sqrt(A0),
        )
        ** 2
    )
    Ca = np.divide(
        np.multiply(
            np.multiply(A0, 2),
            np.add(
                np.multiply(
                    A0, np.divide(((P.flatten()[nvec] - p0.flatten()[nvec])), beta)
                ),
                np.sqrt(A0),
            ),
        ),
        beta,
    )
    Alm = A.flatten("F")

    #%% flatten indices
    I = I.flatten("F")
    J = J.flatten("F")
    H = H.flatten("F")
    Kwk = Kwk.flatten("F")
    Iwk = Iwk.flatten("F")
    Jwk = Jwk.flatten("F")
    Hwk = Hwk.flatten("F")

    all_I = np.concatenate((I, Iwk, ILM, JLM))
    all_J = np.concatenate((J, Jwk, JLM, ILM))
    all_H = np.concatenate((H, Hwk, HLM))

    # all_Hb=all_H*0+1
    gnode = np.subtract(gnode, 1)

    return (
        L,
        Q,
        t,
        P,
        all_H,
        all_I,
        all_J,
        bcw,
        Pm1,
        Pm2,
        Qm1,
        Qm2,
        A,
        Ca,
        nvec,
        k,
        C1,
        C2,
        WKvec,
        ile,
        ilf,
        ilg,
        fLMvecq,
        Alm,
        Kwk,
        KLM,
        inflow,
        bc_cor1,
        bc_cor2,
        bc_cor3,
        LV_pres,
        A0,
        p0,
        beta,
        gnode,
        nvecq,
        upw,
        dnw,
        qext,
        pn,
        i,
        Qwkm1,
        Qwk,
    )


def solver(
    inletp,
    mu,
    rho,
    max_cycle,
    tol,
    ncycle,
    L,
    Q,
    t,
    P,
    all_H,
    all_I,
    all_J,
    bcw,
    Pm1,
    Pm2,
    Qm1,
    Qm2,
    A,
    Ca,
    nvec,
    k,
    C1,
    C2,
    WKvec,
    ile,
    ilf,
    ilg,
    fLMvecq,
    Alm,
    Kwk,
    KLM,
    inflow,
    bc_cor1,
    bc_cor2,
    bc_cor3,
    LV_pres,
    A0,
    p0,
    beta,
    gnode,
    nvecq,
    upw,
    dnw,
    qext,
    pn,
    i,
    Qwkm1,
    Qwk,
):

    # %% Start code for time loop
    eps = 2
    cnt = -1

    sol_Q = np.zeros((np.size(Q), np.size(t), ncycle))
    sol_P = np.zeros((np.size(P), np.size(t), ncycle))
    sol_ffr = np.zeros((np.size(P), 1, ncycle))

    # Takes the sparse matrix creation outside of the main loop
    f_zeros = np.zeros(np.size(all_H))
    K_zeros = np.zeros(np.size(all_I))
    K_empty = scipy.sparse.csc_matrix((K_zeros, (all_I, all_J)))
    f_empty = scipy.sparse.csc_matrix((f_zeros, (all_H, f_zeros.astype(int))))
    f_zeros = f_zeros.astype(int)

    # Used for summing unique values in sparse matrix assignment
    all_IJ_1D = all_I * np.size(all_I) + all_J
    all_IJ_1D = pd.factorize(all_IJ_1D, sort=True)[0]
    all_IJ_unique = np.unique(np.array([all_I, all_J]), axis=1)
    all_H_unique = np.unique(all_H)
    all_H_zeros = np.zeros(np.size(all_H_unique), dtype=int)

    # Removes bcw mask outside of main loop
    bcw_mask = np.ones(K_empty.shape[0], dtype=bool)
    bcw_mask[bcw] = False

    start = time.time()
    while eps > tol and cnt < max_cycle:
        cnt = cnt + 1

        for j in range(0, np.size(t)):
            if cnt == 0 and j == 0:
                Pm1[bcw] = P[bcw]
                Pm2[bcw] = P[bcw]

            dqdx = (Qm1.flatten()[nvecq] ** 2) / (A)
            dqdx = (dqdx[0, 1, :] - dqdx[0, 0, :]) / L[0, 0, :]

            Ke, fe, Keb, feb = Solver_Files.Stiffness_Matrix(
                L,
                Qm1.flatten()[nvecq],
                Qm2.flatten()[nvecq],
                Pm1.flatten()[nvec],
                Pm2.flatten()[nvec],
                A,
                Ca,
                nvec,
                dqdx.flatten("F")[upw],
                cnt,
                rho,
                mu,
                k,
            )

            fewk = Solver_Files.Windkessel_Model(
                C1, C2, Pm1.flatten()[WKvec], Pm2.flatten()[WKvec], ile, ilf, ilg, k
            )

            feLM = (
                -rho / 2 * Q.flatten()[fLMvecq[:, 0]] ** 2 / Alm[fLMvecq[:, 0]] ** 2
                + rho / 2 * Q.flatten()[fLMvecq[:, 1]] ** 2 / Alm[fLMvecq[:, 1]] ** 2
            ) * 0

            all_K = np.concatenate((Ke, Kwk, KLM, KLM))
            all_f = np.concatenate((fe, fewk, feLM))

            # Updates sparse matrix rather than creating a new one with each loop
            all_K = np.bincount(all_IJ_1D, weights=all_K)
            all_f = np.bincount(all_H, weights=all_f)
            K_empty[all_IJ_unique[0, :], all_IJ_unique[1, :]] = all_K
            f_empty[all_H_unique, all_H_zeros] = all_f

            # External Flows
            qext[0] = inflow[j]
            f_empty = f_empty + qext

            # Implement boundary conditions
            P[bc_cor2] = LV_pres[j]
            P[0] = inletp[j]
            f_empty = f_empty - K_empty[:, bcw] * P[bcw]
            f = np.delete(f_empty, bcw, 0)

            # K = Solver_Files.Arrange(K_empty, bcw)
            K = K_empty[bcw_mask][:, bcw_mask]

            # Solve the system
            pp1 = scipy.sparse.linalg.spsolve(K, f)
            # pp1=np.linalg.solve(K,f)
            P[pn, 0] = pp1.data

            Pnode = P.flatten()[nvec]

            # Q.flatten()[nvecq]=[Keb[0,0,i]*Pnode[0,0,i]+Keb[2,0,i]*Pnode[0,1,i]-feb[1,0,i],-(Keb[1,0,i]*Pnode[0,0,i]+Keb[3,0,i]*Pnode[0,1,i]-feb[1,0,i])]

            Q[nvecq[:, 0, :].flatten("F"), 0] = (
                Keb[0, 0, i] * Pnode[0, 0, i]
                + Keb[2, 0, i] * Pnode[0, 1, i]
                - feb[0, 0, i]
            )
            Q[nvecq[:, 1, :].flatten("F"), 0] = -(
                Keb[1, 0, i] * Pnode[0, 0, i]
                + Keb[3, 0, i] * Pnode[0, 1, i]
                - feb[1, 0, i]
            )

            pnt = np.mod(cnt, ncycle - 1)

            A = (
                np.add(
                    np.multiply(
                        A0, np.divide(((P.flatten()[nvec] - p0.flatten()[nvec])), beta)
                    ),
                    np.sqrt(A0),
                )
                ** 2
            )
            Ca = np.divide(
                np.multiply(
                    np.multiply(A0, 2),
                    np.add(
                        np.multiply(
                            A0,
                            np.divide(((P.flatten()[nvec] - p0.flatten()[nvec])), beta),
                        ),
                        np.sqrt(A0),
                    ),
                ),
                beta,
            )
            Alm = A.flatten("F")

            # Update old solutions
            Pm2 = Pm1
            Pm1 = P
            Qm2 = Qm1
            Qm1 = Q
            Qwkm2 = Qwkm1
            Qwkm1 = Qwk

            sol_Q[:, j, pnt] = Q.flatten()
            sol_P[:, j, pnt] = P.flatten()

        sol_ffr[:, 0, pnt] = np.mean(sol_P[:, :, pnt], 1) / np.mean(sol_P[0, :, pnt], 0)

    end = time.time()
    logger.info(
        f"Main solver completed in {end - start:.3f}s.\nTotal time steps: {np.size(t)}"
    )

    return sol_ffr[:, 0, pnt], gnode


# main FFR code
def main():
    """The main FFR code

    For the setup, the following procedures are performed:
    - Loads in spacial mesh.
    - Loads in model parameters.
    - Loads in input parameters (inflow etc.)
    - Interpolates input parameters to create uniform temporal mesh.
    - Interpolates spacial mesh to create uniform spacial mesh.
    - Creates a nodal mesh.
    - Gets the indexes for the parent and daughter vessels along with junction indexes.
    - Sets the initial wave speed for each element.
    - Calculates the flow distribution and (5 elem) Windkessel parameters.
    - Gets the position of the Windkessel models.
    - Vectorises area, length, pressure, flow, upwind and downwind arrays.
    - Calculates radius (from area) and beta.
    - Vectorises the Windkessel parameters into a single array.
    - Calculates the Lagrange multipliers.
    - Sets the initial pressures for arteries and veins.
    - Sets the initial area and compliance.

    Performs the main functions involving the setup of the vasculature and solver parameters,
    followed by performing the ETM solver on the system for flows.

    Returns:

        FFR (ndarry) : A 1D array containing the FFR values at each node.
        gnode (ndarry) : A Nx2 2D array of the start and end nodes for each vessel, where N is the number of vessels.


    Todo:
        * @todo Split function into three functions (setup, solver and main). @tl @eh
        * @todo Use a config dictionary to pass network parameters. @tl
        * @todo Condense solver arrays @tl @eh
        * @todo Description of input parameters for different networks.
    """

    # Loads in vessel structure and element lengths and radii.
    (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads,
    ) = load_mat_input(matinput_file="data/MatInput.mat")

    # Loads in solver parameters.
    dx, dt, rho, mu, xi, max_cycle, ncycle, tol = User_Variables(
        filename="data/user_variables.toml"
    )

    # Loads in flow parameters.
    dt_in, t, inflow, inletp, LV_pres = input_parameters(
        filename="data/Input_Variables.mat"
    )

    # Passes arguments in relevant classes for ease of readability.
    vasc_mesh = Vasculature_Mesh(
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
        inletp,
        LV_pres,
    )
    model_params = Model_Parameters(
        rho,
        mu,
        xi,
        max_cycle,
        ncycle,
        tol,
    )

    (
        L,
        Q,
        t,
        P,
        all_H,
        all_I,
        all_J,
        bcw,
        Pm1,
        Pm2,
        Qm1,
        Qm2,
        A,
        Ca,
        nvec,
        k,
        C1,
        C2,
        WKvec,
        ile,
        ilf,
        ilg,
        fLMvecq,
        Alm,
        Kwk,
        KLM,
        inflow,
        bc_cor1,
        bc_cor2,
        bc_cor3,
        LV_pres,
        A0,
        p0,
        beta,
        gnode,
        nvecq,
        upw,
        dnw,
        qext,
        pn,
        i,
        Qwkm1,
        Qwk,
    ) = setup(
        vasc_mesh,
        model_params,
    )

    FFR, gnode = solver(
        inletp,
        mu,
        rho,
        max_cycle,
        tol,
        ncycle,
        L,
        Q,
        t,
        P,
        all_H,
        all_I,
        all_J,
        bcw,
        Pm1,
        Pm2,
        Qm1,
        Qm2,
        A,
        Ca,
        nvec,
        k,
        C1,
        C2,
        WKvec,
        ile,
        ilf,
        ilg,
        fLMvecq,
        Alm,
        Kwk,
        KLM,
        inflow,
        bc_cor1,
        bc_cor2,
        bc_cor3,
        LV_pres,
        A0,
        p0,
        beta,
        gnode,
        nvecq,
        upw,
        dnw,
        qext,
        pn,
        i,
        Qwkm1,
        Qwk,
    )

    return FFR, gnode


if __name__ == "__main__":

    FFR, gnode = main()

    # to find the FFR in each vessel can use the following lines of code:
    # FFR in vessel 1 is FFR[gnode[0,0]:gnode[0,1]]
    # FFR in vessel 2 is FFR[gnode[1,0]:gnode[1,1]]
    # FFR in each vessel follows a similar pattern

    # for the purposes of testing I have hard codded the following to ensure
    # continuity of FFR across the vessel junction
    ffr1 = FFR[gnode[0, 0] : gnode[0, 1]]
    ffr2 = FFR[gnode[1, 0] : gnode[1, 1]]
    ffr3 = FFR[gnode[2, 0] : gnode[2, 1]]
    ffr4 = FFR[gnode[3, 0] : gnode[3, 1]]
    ffr5 = FFR[gnode[4, 0] : gnode[4, 1]]
    logger.info(
        "FFR completed!\n"
        f"Mean FFR in vessel 1:\t{np.mean(ffr1)}\n"
        f"Mean FFR in vessel 2:\t{np.mean(ffr2)}\n"
        f"Mean FFR in vessel 3:\t{np.mean(ffr3)}\n"
        f"Mean FFR in vessel 4:\t{np.mean(ffr4)}\n"
        f"Mean FFR in vessel 5:\t{np.mean(ffr5)}\n"
    )
