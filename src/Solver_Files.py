# file contains function that the CFD solver utilises when simulating the
# blood flow in the coronary arteries
import numpy as np
from scipy.sparse import csc_matrix


def Stiffness_Matrix(L, Qm1, Qm2, Pm1, Pm2, A, Ca, nvec, dqndx, cnt, rho, mu, k):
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


def Arrange(K, bcw):

    K = K.toarray()
    K = np.delete(K, bcw, 0)
    K = np.delete(K, bcw, 1)

    K = csc_matrix(K)

    return K
