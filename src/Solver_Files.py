""" 
file contains function that the CFD solver utilises when simulating the
blood flow in the coronary arteries
"""
#! /usr/bin/env python

# Module imports
import numpy as np
from loguru import logger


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
        nvec (ndarry) : 3D array of the element vectors @todo word this better.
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

    Todo:
        * @todo add a function description.
    """

    # Logging
    if log:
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

    no_elements = np.size(L)

    La = rho / A
    d = Ca / (A ** 1.5)
    D = 2 * np.sqrt(A / np.pi)

    if cnt > 3:
        Gamma = 50 / D + 200
    else:
        Gamma = np.zeros((1, 2, no_elements))

    dtaudx = -22 * mu * Qm1 * np.pi / (A ** 2)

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
            "Variable\tType\t\t\tShape\n"
            f"Keb:\t{type(Keb)},\t{Keb.shape}\n"
            f"feb:\t{type(feb)},\t{feb.shape}\n"
            f"Ke:\t{type(Ke)},\t{Ke.shape}\n"
            f"fe:\t{type(fe)},\t{fe.shape}\n"
        )
    return Keb, feb, Ke, fe


def Windkessel_Model(Ca, Cv, P1, P2, ile, ilf, ilg, k):
    """@todo add a function description.

    Args:
        Ca @todo add a variable description.
        Cv @todo add a variable description.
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
