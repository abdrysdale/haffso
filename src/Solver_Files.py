""" 
file contains function that the CFD solver utilises when simulating the
blood flow in the coronary arteries
"""
#! /usr/bin/env python

# Module imports
import numpy as np
import scipy
from loguru import logger


def Stiffness_Matrix(L, Qm1, Qm2, Pm1, Pm2, A, Ca, nvec, dqndx, cnt, rho, mu, k):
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
        nvec (ndarry) : 3D array of the element vectors @todo word this better.
            Array size must be 1x2xN, where N is the number of elements.
        dqndx (ndarry) : 3D array of the element dq^n/dx.
            Array size must be 1x2xN, where N is the number of elements.
        cnt (int) : Running count.
        rho (float) : Blood density.
        mu (float) : Blood viscosity.
        k (list) : @todo not sure what these constants are.

    Returns:

        Keb (ndarry) : A 1D array of the flattened Ke matrix.
        feb (ndaryy) : A 1D array of the flattered fe vector.
        Ke (ndarry) : A 3D array of the Ke matrix.
           Array size should be 4x1xN, where N is the total number of elements.
        fe (ndarry) : A 3D array of the fe vector.
           Array size should be 2x1xN, where N is the total number of elements.
    """

    # Tests first instance only
    if cnt == 0:
        logger.debug(
            "Stiffness_Matrix called with the following parameters:\n"
            "Variable\tType\t\t\tShape\n"
            f"L:\t{type(L)},\t{L.shape}\n"
            f"Qm1:\t{type(Qm1)},\t{Qm1.shape}\n"
            f"Qm2:\t{type(Qm2)},\t{Qm2.shape}\n"
            f"Pm1:\t{type(Pm1)},\t{Pm1.shape}\n"
            f"Pm2:\t{type(Pm2)},\t{Pm2.shape}\n"
            f"A:\t{type(A)},\t{A.shape}\n"
            f"Ca:\t{type(Ca)},\t{Ca.shape}\n"
            f"nvec:\t{type(nvec)},\t{nvec.shape}\n"
            f"dqndx:\t{type(dqndx)},\t{dqndx.shape}\n"
            "\n--//--\t\t--//--\t\t\tValue\n"
            f"cnt:\t{type(cnt)},\t\t\t{cnt}\n"
            f"rho:\t{type(rho)},\t\t{rho}\n"
            f"mu:\t{type(mu)},\t\t{mu}\n"
            f"k:\t{type(k)},\t\t\t{k}\n"
        )

    La = np.divide(rho, A)
    d = Ca / A / np.sqrt(A)
    D = 2 * np.sqrt(A / np.pi)

    if cnt > 3:
        Gamma = np.array([[100.0 / D[0, 0, :] + 400], [100 / D[0, 1, :] + 400]]) * 0.5
    else:
        Gamma = np.array([[100.0 / D[0, 0, :] + 400], [100 / D[0, 1, :] + 400]]) * 0

    dtaudx = np.array(
        [
            [-22 * mu * Qm1[0, 0, :] * np.pi / (A[0, 0, :] ** 2)],
            [-22 * mu * Qm1[0, 1, :] * np.pi / (A[0, 1, :] ** 2)],
        ]
    )

    Fe1 = k[0] * Ca[:, 0, :] * L[:, :, :] / 2
    Fe2 = k[0] * Ca[:, 1, :] * L[:, :, :] / 2
    Fe3 = -np.ones((1, 1, np.shape(nvec)[2])) - k[0] * d[:, 0, :] * Gamma[0, :, :]
    Fe4 = np.ones((1, 1, np.shape(nvec)[2])) + k[0] * d[:, 1, :] * Gamma[1, :, :]

    Ge1 = -np.ones((1, 1, np.shape(nvec)[2]))
    Ge2 = np.ones((1, 1, np.shape(nvec)[2]))
    Ge3 = k[0] * La[:, 0, :] * L[:, :, :] / 2
    Ge4 = k[0] * La[:, 1, :] * L[:, :, :] / 2

    X = (dtaudx[0, :, :] - La[:, 0, :] * dqndx[:, 0, :]) + (
        dtaudx[1, :, :] - La[:, 1, :] * dqndx[:, 1, :]
    )

    he1 = (
        np.zeros((1, 1, np.shape(nvec)[2]))
        + +Ca[:, 0, :] * L[:, :, :] / 2 * (-k[1] * Pm1[0, 0, :] - k[2] * Pm2[0, 0, :])
        + +Ca[:, 1, :] * L[:, :, :] / 2 * (-k[1] * Pm1[0, 1, :] - k[2] * Pm2[0, 1, :])
    )

    he2 = (
        X * L[:, :, :] / 2
        + La[:, 0, :] * L[:, :, :] / 2 * (-k[1] * Qm1[0, 0, :] - k[2] * Qm2[0, 0, :])
        + La[:, 1, :] * L[:, :, :] / 2 * (-k[1] * Qm1[0, 1, :] - k[2] * Qm2[0, 1, :])
        - d[:, 0, :] * Gamma[0, :, :] * (-k[1] * Pm1[0, 0, :] - k[2] * Pm2[0, 0, :])
        + d[:, 1, :] * Gamma[1, :, :] * (-k[1] * Pm1[0, 1, :] - k[2] * Pm2[0, 1, :])
    )

    Ke1 = (-Ge4 * Fe1 + Ge2 * Fe3) / (Ge1 * Ge4 - Ge2 * Ge3)
    Ke2 = (-Ge4 * Fe2 + Ge2 * Fe4) / (Ge1 * Ge4 - Ge2 * Ge3)
    Ke3 = (-Ge3 * Fe1 + Ge1 * Fe3) / (Ge1 * Ge4 - Ge2 * Ge3)
    Ke4 = (-Ge3 * Fe2 + Ge1 * Fe4) / (Ge1 * Ge4 - Ge2 * Ge3)

    fe1 = (-Ge4 * he1 + Ge2 * he2) / (Ge1 * Ge4 - Ge2 * Ge3)
    fe2 = (-Ge3 * he1 + Ge1 * he2) / (Ge1 * Ge4 - Ge2 * Ge3)

    Ke = np.zeros((4, 1, np.size(Ke1)))
    fe = np.zeros((2, 1, np.size(Ke1)))

    Ke[0, 0, :] = Ke1
    Ke[1, 0, :] = Ke3
    Ke[2, 0, :] = Ke2
    Ke[3, 0, :] = Ke4
    fe[0, 0, :] = fe1
    fe[1, 0, :] = fe2

    feb = fe.flatten("F")
    Keb = Ke.flatten("F")

    if cnt == 0:
        logger.debug(
            "Stiffness_Matrix returning the following parameters:\n"
            "Variable\tType\t\t\tShape\n"
            f"Keb:\t{type(Keb)},\t{Keb.shape}\n"
            f"feb:\t{type(feb)},\t{feb.shape}\n"
            f"Ke:\t{type(Ke)},\t{Ke.shape}\n"
            f"fe:\t{type(fe)},\t{fe.shape}\n"
        )
    return Keb, feb, Ke, fe


def Windkessel_Model(Ca, Cv, P1, P2, ile, ilf, ilg, k):

    fe = np.zeros((1, 2, np.shape(P1)[2]))

    fe1 = Ca[ilg] * (-k[1] * P1[0, 0, ile] - k[2] * P2[0, 0, ile]) - Ca[ilg] * (
        -k[1] * P1[0, 1, ile] - k[2] * P2[0, 1, ile]
    )
    fe2 = -Ca[ilg] * (-k[1] * P1[0, 0, ile] - k[2] * P2[0, 0, ile]) + Ca[ilg] * (
        -k[1] * P1[0, 1, ile] - k[2] * P2[0, 1, ile]
    )
    fe3 = Cv[ilg] * (-k[1] * P1[0, 0, ilf] - k[2] * P2[0, 0, ilf]) - Cv[ilg] * (
        -k[1] * P1[0, 1, ilf] - k[2] * P2[0, 1, ilf]
    )
    fe4 = -Cv[ilg] * (-k[1] * P1[0, 0, ilf] - k[2] * P2[0, 0, ilf]) + Cv[ilg] * (
        -k[1] * P1[0, 1, ilf] - k[2] * P2[0, 1, ilf]
    )
    fe[0, 0, ile] = fe1
    fe[0, 1, ile] = fe2
    fe[0, 0, ilf] = fe3
    fe[0, 1, ilf] = fe4

    fet = fe.flatten("F")

    return fet


def Arrange(mat, indices):
    """
    Remove the rows and columns (denoted by ``indices``) from the CSC sparse matrix ``mat``.
    WARNING: Indices of altered axes are reset in the returned matrix
    """

    row_mask = np.ones(mat.shape[0], dtype=bool)
    row_mask[indices] = False
    col_mask = np.ones(mat.shape[1], dtype=bool)
    col_mask[indices] = False
    return mat[row_mask][:, col_mask]
