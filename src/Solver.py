#! /usr/bin/env python
""" 
File contains function that the CFD solver utilises when simulating the
blood flow in the coronary arteries
"""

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
from tqdm import tqdm

# Debugging
import matplotlib.pyplot as plt

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Load_Inputs
from src import Mesh_Creation_Functions as MCF
from src import Parameter_Estimations

# Slow windkessel model just to get stuff to work
def slow_windkessel(C, R, Z, P1, P2, k):

    Ce = np.zeros((4,4))
    Ce[1,1] = C
    Ce[1,2] = - C
    Ce[3,1] = - C
    Ce[3,2] = C

    Re = np.array([
                    [ 1/Z, -1/Z, 0, 0],
                    [-1/Z, 1/Z + 1/R,0, -1/R],
                    [0, -1/R, 0, 1/R],
                    [0, 0, 0, 0],
                ])

    Ke = k[0] * Ce + Re
    fe = np.matmul(Ce, -k[1] * P1 - k[2] * P2)

    return Ke, fe

# Stiffness Matrix
def Stiffness_Matrix(
    L, Qm1, Qm2, Pm1, Pm2, A, Ca, nvec, dqndx, cnt, rho, mu, k, log=False
):
    """

    Finds the matricies F_e and K_e.

    Args:

        L (ndarry) : 3D array of the element lengths.
            Array size must be 1x1xN, where N is the number of elements.
        Qm1 (ndarry) : 3D array of the element flows.
            Array size must be 1x2xN, where N is the number of elements.
        Qm2 (ndarry) : 3D array of the element flows.
            Array size must be 1x2xN, where N is the number of elements.
        Pm1 (ndarry) : 3D array of the element pressures.
            Array size must be 1x2xN, where N is the number of elements.
        Pm2 (ndarry) : 3D array of the element pressures.
            Array size must be 1x2xN, where N is the number of elements.
        A (ndarry) : 3D array of the element areas.
            Array size must be 1x2xN, where N is the number of elements.
        Ca (ndarry) : 3D array of the element compliance.
            Array size must be 1x2xN, where N is the number of elements.
        nvec (ndarry) : 3D array of the element vectors.
            Array size must be 1x2xN, where N is the number of elements.
        dqndx (ndarry) : 3D array of the element dq^n/dx.
            Array size must be 1x2xN, where N is the number of elements.
        cnt (int) : Running count.
        rho (float) : Blood density.
        mu (float) : Blood viscosity.
        k (list) : Constants (floats) for second order backward difference in time.
        log (bool, option) : Whether to display logs. Default is False.

    Returns:

        Keb (ndarry) : A 1D array of the flattened Ke matrix.
        feb (ndaryy) : A 1D array of the flattered fe vector.
        Ke (ndarry) : A 3D array of the Ke matrix.
           Array size should be 4x1xN, where N is the total number of elements.
        fe (ndarry) : A 3D array of the fe vector.
           Array size should be 2x1xN, where N is the total number of elements.
    """

    # Logging
    if log:
        logger.debug(
            "Stiffness_Matrix called with the following parameters:\n"
            "Variable\tMean\t\t\tShape\n"
            f"L:\t{np.mean(L)},\t{L.shape}\n"
            f"Qm1:\t{np.mean(Qm1)},\t{Qm1.shape}\n"
            f"Qm2:\t{np.mean(Qm2)},\t{Qm2.shape}\n"
            f"Pm1:\t{np.mean(Pm1)},\t{Pm1.shape}\n"
            f"Pm2:\t{np.mean(Pm2)},\t{Pm2.shape}\n"
            f"A:\t{np.mean(A)},\t{A.shape}\n"
            f"Ca:\t{np.mean(Ca)},\t{Ca.shape}\n"
            f"nvec:\t{np.mean(nvec)},\t{nvec.shape}\n"
            f"dqndx:\t{np.mean(dqndx)},\t{dqndx.shape}\n"
            "\n--//--\t\tType\t\t\tValue\n"
            f"cnt:\t{type(cnt)},\t\t\t{cnt}\n"
            f"rho:\t{type(rho)},\t\t{rho}\n"
            f"mu:\t{type(mu)},\t\t{mu}\n"
            f"k:\t{type(k)},\t\t\t{k}\n"
        )

    no_elements = np.size(L)

    La = rho / A
    d = Ca / (A ** 1.5)
    D = 2 * np.sqrt(A / np.pi)

    if cnt > 3:
        Gamma = 50 / D + 200
    else:
        Gamma = np.zeros((1, 2, no_elements))

    dtaudx = -8 * mu * Qm1 * np.pi / (A ** 2)

    Fe = np.zeros((1, 4, no_elements))
    Fe[0, :2, :] = k[0] * Ca * L / 2
    Fe[0, 2:, :] = 1 + k[0] * d * Gamma
    Fe[0, 2, :] *= -1

    Ge = np.ones((1, 4, no_elements))
    Ge[0, 0, :] -= 2
    Ge[0, 2:, :] = k[0] * La * L / 2

    X = np.sum(dtaudx - La * dqndx, axis=1)

    he = np.zeros((1, 2, no_elements))
    he[0, 0, :] = np.sum(
        Ca * L / 2 * (-k[1] * Pm1 - k[2] * Pm2),
        axis=1,
    )
    he[0, 1, :] = (
        X * L / 2
        + np.sum(
            La * L / 2 * (-k[1] * Qm1 - k[2] * Qm2),
            axis=1,
        )
        + np.diff(
            d * Gamma * (-k[1] * Pm1 - k[2] * Pm2),
            axis=1,
        )
    )

    # Assembles the K matrix and f vector
    Ke = np.zeros((1, 4, no_elements))
    fe = np.zeros((1, 2, no_elements))
    Keb = np.zeros(np.size(Ke))
    feb = np.zeros(np.size(fe))

    Ke[0, 0, :] = -Ge[0, 3, :] * Fe[0, 0, :] + Ge[0, 1, :] * Fe[0, 2, :]
    Ke[0, 1, :] = -Ge[0, 2, :] * Fe[0, 0, :] + Ge[0, 0, :] * Fe[0, 2, :]
    Ke[0, 2, :] = -Ge[0, 3, :] * Fe[0, 1, :] + Ge[0, 1, :] * Fe[0, 3, :]
    Ke[0, 3, :] = -Ge[0, 2, :] * Fe[0, 1, :] + Ge[0, 0, :] * Fe[0, 3, :]
    Ke /= Ge[0, 0, :] * Ge[0, 3, :] - Ge[0, 1, :] * Ge[0, 2, :]

    fe[0, 0, :] = -Ge[0, 3, :] * he[0, 0, :] + Ge[0, 1, :] * he[0, 1, :]
    fe[0, 1, :] = -Ge[0, 2, :] * he[0, 0, :] + Ge[0, 0, :] * he[0, 1, :]
    fe /= Ge[0, 0, :] * Ge[0, 3, :] - Ge[0, 1, :] * Ge[0, 2, :]

    # Reshapes for final output
    Ke = Ke.reshape(4, 1, no_elements)
    fe = fe.reshape(2, 1, no_elements)
    Keb = Ke.flatten("F")
    feb = fe.flatten("F")

    if log:
        logger.debug(
            "Stiffness_Matrix returning the following parameters:\n"
            "Variable\tMean\t\t\tShape\n"
            f"Keb:\t{np.mean(Keb)},\t{Keb.shape}\n"
            f"feb:\t{np.mean(feb)},\t{feb.shape}\n"
            f"Ke:\t{np.mean(Ke)},\t{Ke.shape}\n"
            f"fe:\t{np.mean(fe)},\t{fe.shape}\n"
        )
    return Keb, feb, Ke, fe


# Windkessel Model
def Windkessel_Model(C1, C2, P1, P2, ile, ilf, ilg, k, element=5):
    """@todo add a function description.

    Args:
        C1 @todo add a variable description.
        C2 @todo add a variable description.
        P1 @todo add a variable description.
        P2 @todo add a variable description.
        ile @todo add a variable description.
        ilf @todo add a variable description.
        ilg @todo add a variable description.
        k (list) : Constants (floats) for second order backward difference in time.

    Returns:
        fet @todo add a variable description.

    Todo:
        * @todo add a function description.
        * @todo add variable descriptions.
    """

    # Case for the 5 element model
    if element == 5:
        fe = np.zeros((1, 2, np.shape(P1)[2]))
        fe1 = C1[ilg] * (-k[1] * P1[0, 0, ile] - k[2] * P2[0, 0, ile]) - C1[ilg] * (
            -k[1] * P1[0, 1, ile] - k[2] * P2[0, 1, ile]
        )
        fe2 = -C1[ilg] * (-k[1] * P1[0, 0, ile] - k[2] * P2[0, 0, ile]) + C1[ilg] * (
            -k[1] * P1[0, 1, ile] - k[2] * P2[0, 1, ile]
        )
        fe3 = C2[ilg] * (-k[1] * P1[0, 0, ilf] - k[2] * P2[0, 0, ilf]) - C2[ilg] * (
            -k[1] * P1[0, 1, ilf] - k[2] * P2[0, 1, ilf]
        )
        fe4 = -C2[ilg] * (-k[1] * P1[0, 0, ilf] - k[2] * P2[0, 0, ilf]) + C2[ilg] * (
            -k[1] * P1[0, 1, ilf] - k[2] * P2[0, 1, ilf]
        )
        fe[0, 0, ile] = fe1
        fe[0, 1, ile] = fe2
        fe[0, 0, ilf] = fe3
        fe[0, 1, ilf] = fe4
        fet = fe.flatten("F")

    # Case for the 3 element model
    elif element == 3:

        fet = np.zeros((1, 2, P1.shape[2]))
        fet[0, 0, ile] = C1[ilg] * (
            k[1] * (P1[0, 1, ile] - P1[0, 0, ile])
            + k[2] * (P2[0, 1, ile] - P2[0, 0, ile])
        )
        fet[0, 1, ile] = C1[ilg] * (
            k[1] * (P1[0, 0, ile] - P1[0, 1, ile])
            + k[2] * (P2[0, 0, ile] - P2[0, 1, ile])
        )

        fet = fet.flatten("F")

    else:
        logger.critical(f"A {element} element model hasn't been implemented yet.")
        raise NotImplementedError

    return fet


# Main solver function
def solver(vasc_mesh):

    # Loads in input parameters from Vascular_Mesh object.
    inlet_pres = vasc_mesh.inlet_pres
    mu = vasc_mesh.mu
    rho = vasc_mesh.rho
    max_cycle = vasc_mesh.max_cycle
    tol = vasc_mesh.tol
    ncycle = vasc_mesh.ncycle
    L = vasc_mesh.elem_lengths
    Q = vasc_mesh.Q
    t = vasc_mesh.t
    dt = vasc_mesh.dt
    P = vasc_mesh.P
    all_H = vasc_mesh.all_H
    all_I = vasc_mesh.all_I
    all_J = vasc_mesh.all_J
    bcw = vasc_mesh.bcw
    Pm1 = vasc_mesh.Pm1
    Pm2 = vasc_mesh.Pm2
    Qm1 = vasc_mesh.Qm1
    Qm2 = vasc_mesh.Qm2
    A = vasc_mesh.A
    Ca = vasc_mesh.Ca
    nvec = vasc_mesh.nvec
    k = vasc_mesh.k
    C1 = vasc_mesh.C1
    C2 = vasc_mesh.C2
    R1 = vasc_mesh.R1
    R2 = vasc_mesh.R2
    WKvec = vasc_mesh.WKvec
    ile = vasc_mesh.ild
    ilf = vasc_mesh.ilf
    ilg = vasc_mesh.ilg
    fLMvecq = vasc_mesh.fLMvecq
    Alm = vasc_mesh.Alm
    Kwk = vasc_mesh.Kwk
    KLM = vasc_mesh.KLM
    inflow = vasc_mesh.inflow
    bc_cor1 = vasc_mesh.boundary_condition_cor1
    bc_cor2 = vasc_mesh.boundary_condition_cor2
    bc_cor3 = vasc_mesh.boundary_condition_cor3
    outlet_pres = vasc_mesh.outlet_pres
    A0 = vasc_mesh.A0
    p0 = vasc_mesh.p0
    pext = vasc_mesh.pext
    beta = vasc_mesh.beta
    global_nodes = vasc_mesh.global_nodes
    nvecq = vasc_mesh.nvecq
    upw = vasc_mesh.upw
    dnw = vasc_mesh.dnw
    qext = vasc_mesh.qext
    pn = vasc_mesh.pn
    i = vasc_mesh.i
    Qwkm1 = vasc_mesh.Qwkm1
    Qwk = vasc_mesh.Qwk

    # Start code for time loop
    eps = 2
    cnt = 0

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

    # Removes scipy solver function out of the main loop
    spsolve = scipy.sparse.linalg.spsolve

    # Sets up a progress bar
    pbar = tqdm(
            total=(max_cycle*t.size),
            desc="Solving system",
    )

    start = time.time()
    for cnt in range(max_cycle):

        # Allows overwriting of initial cycles after the solver is stable.
        pnt = cnt % ncycle

        # Iterates over each time step calculating the pressures.
        for j in range(0, np.size(t)):
            if cnt == 0 and j == 0:
                Pm1[bcw] = np.copy(P[bcw])
                Pm2[bcw] = np.copy(P[bcw])
                fLMvecq -= 1

            dqdx = (Qm1.flatten()[nvecq] ** 2) / (A)
            dqdx = (dqdx[0, 1, :] - dqdx[0, 0, :]) / L[0, 0, :]

            Ke, fe, Keb, feb = Stiffness_Matrix(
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
                log=False,
            )

            feLM = (
                -rho / 2 * Q.flatten()[fLMvecq[:, 0]] ** 2 / Alm[fLMvecq[:, 0]] ** 2
                + rho / 2 * Q.flatten()[fLMvecq[:, 1]] ** 2 / Alm[fLMvecq[:, 1]] ** 2
            )

            fewk = Windkessel_Model(
                C1, C2, Pm1.flatten()[WKvec], Pm2.flatten()[WKvec], ile, ilf, ilg, k, 
                element=vasc_mesh.wk_model,
            )

            Kwk = np.zeros(Kwk.shape)
            fewk = np.zeros(fewk.shape)

            all_K = np.concatenate((Ke, Kwk, KLM, KLM))
            all_f = np.concatenate((fe, fewk, feLM))

            # Updates sparse matrix rather than creating a new one with each loop
            all_K = np.bincount(all_IJ_1D, weights=all_K)
            all_f = np.bincount(all_H, weights=all_f)
            K_empty[all_IJ_unique[0, :], all_IJ_unique[1, :]] = all_K
            f_empty[all_H_unique, all_H_zeros] = all_f

            for iel in range(int(WKvec.shape[2]/3)):
                idx = np.array([
                                WKvec[0, 0, 3*iel], 
                                WKvec[0, 1, 3*iel],
                                WKvec[0, 1, 3*iel] + 1,
                                WKvec[0, 1, 3*iel] + 2,
                            ])
                Ke1, fe1 = slow_windkessel(
                                C1[iel],
                                R2[iel],
                                R1[iel],
                                Pm1[idx],
                                Pm2[idx],
                                k,
                            )
                for kel, x in enumerate(idx):
                    K_empty[x, idx] = K_empty[x, idx] + Ke1[kel, :]
                f_empty[idx] = f_empty[idx] + fe1

            # Implement boundary conditions
            #P[bc_cor1] = outlet_pres[j]
            #P[bc_cor2] = outlet_pres[j]
            #P[0] = inlet_pres[j]
            f_empty = f_empty - K_empty[:, bcw] * P[bcw]
            f = np.delete(f_empty, bcw, 0)
            K = K_empty[bcw_mask][:, bcw_mask]

            # External Flows
            f[0] += inflow[j]

            # Solve the system
            pp1 = spsolve(K, f)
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

            # Updates area and compliance
            A = (
                A0 * (P[nvec, 0] - p0[nvec, 0] - pext[nvec, 0]) / beta + np.sqrt(A0)
            ) ** 2
            Ca = (
                2
                * A0
                * (A0 * (P[nvec, 0] - p0[nvec, 0] - pext[nvec, 0]) + np.sqrt(A0) * beta)
                / (beta ** 2)
            )
            Alm = A.flatten("F")

            # Update old solutions
            Pm2 = np.copy(Pm1)
            Pm1 = np.copy(P)
            Qm2 = np.copy(Qm1)
            Qm1 = np.copy(Q)
            Qwkm2 = Qwkm1
            Qwkm1 = Qwk

            sol_Q[:, j, pnt] = Q.flatten()
            sol_P[:, j, pnt] = P.flatten()

            # Updates the progress bar
            pbar.update(1)

        sol_ffr[:, 0, pnt] = np.mean(sol_P[:, :, pnt], 1) / np.mean(sol_P[0, :, pnt], 0)

    end = time.time()

    # Closes the progress bar
    pbar.close()

    # Converts from Ba to kPa
    sol_P = sol_P / 1e4  

    # Flattens all time axis into one axis.
    all_Q = sol_Q.reshape(sol_Q.shape[0], sol_Q.shape[1] * ncycle, order="F")
    all_P = sol_P.reshape(sol_P.shape[0], sol_P.shape[1] * ncycle, order="F")
    all_ffr = sol_ffr.reshape(sol_ffr.shape[0], sol_ffr.shape[1] * ncycle, order="F")
    all_t = np.zeros((t.size, ncycle)) + t[:,None]
    all_t += np.arange(ncycle) * t[-1]
    all_t = all_t.reshape(ncycle * t.size, order="F")

    logger.info(
        f"Main solver completed in {end - start:.3f}s.\n"
        f"Total time steps: {np.size(t)}\n"
        f"Total cycles: {max_cycle}/{ncycle}\n"
        f"Time per cycle: {(end - start)/max_cycle:.3f}s\n"
    )
    return all_Q, all_P, all_ffr, all_t, global_nodes
