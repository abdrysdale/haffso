#! /usr/bin/env python

# Python imports
import sys
import os
import time

# Module imports
import numpy as np
from loguru import logger
from scipy import sparse

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Solver_Files as solver

# Tests stiffness matrix
def test_Stiffnex_Matrix():

    # Tolerance
    tol = 1e-12

    # Sets up input parameters
    no_elements = 10
    no_junctions = 5

    lengths = np.random.rand(1, 1, no_elements)
    flow_1 = np.random.rand(1, 2, no_elements)
    flow_2 = np.random.rand(1, 2, no_elements)
    pres_1 = np.random.rand(1, 2, no_elements)
    pres_2 = np.random.rand(1, 2, no_elements)
    areas = np.random.rand(1, 2, no_elements)
    compliance = np.random.rand(1, 2, no_elements)

    nvec = np.ones((1, 2, no_elements))
    random_indexes = np.random.randint(0, high=no_elements, size=no_junctions)
    nvec[0, :, random_indexes] = 2
    nvec = np.cumsum(nvec, axis=2)
    nvec[0, 0, :] -= 1

    dqndx = np.random.rand(1, 2, no_elements)
    rho = 1.0
    mu = 1.0
    k = [1, 1, 1]

    for count in [0, 4]:

        # Gets values from Stiffness_Matrix function
        stiff_start = time.time()
        Keb, feb, Ke, fe = solver.Stiffness_Matrix(
            lengths,
            flow_1,
            flow_2,
            pres_1,
            pres_2,
            areas,
            compliance,
            nvec,
            dqndx,
            count,
            rho,
            mu,
            k,
        )
        stiff_end = time.time()

        # Calculates true values
        test_start = time.time()
        true_Ke = np.zeros((1, 4, no_elements))
        true_fe = np.zeros((1, 2, no_elements))
        true_Keb = np.zeros(np.size(true_Ke))
        true_feb = np.zeros(np.size(true_fe))

        dtaudx = -22 * mu * flow_1 * np.pi / (areas ** 2)

        rho_div_A = rho / areas
        Ca_div_A32 = compliance / (areas ** 1.5)
        diameter = 2 * np.sqrt(areas / np.pi)

        if count > 3:
            Gamma = 50 / diameter + 200
        else:
            Gamma = np.zeros((1, 2, no_elements))

        Fe = np.zeros((1, 4, no_elements))
        Fe[0, :2, :] = k[0] * compliance * lengths / 2
        Fe[0, 2:, :] = 1 + k[0] * Ca_div_A32 * Gamma
        Fe[0, 2, :] *= -1

        Ge = np.ones((1, 4, no_elements))
        Ge[0, 0, :] -= 2
        Ge[0, 2:, :] = k[0] * rho_div_A * lengths / 2

        X = np.sum(dtaudx - rho_div_A * dqndx, axis=1)

        he = np.zeros((1, 2, no_elements))
        he[0, 0, :] = np.sum(
            compliance * lengths / 2 * (-k[1] * pres_1 - k[2] * pres_2),
            axis=1,
        )
        he[0, 1, :] = (
            X * lengths / 2
            + np.sum(
                rho_div_A * lengths / 2 * (-k[1] * flow_1 - k[2] * flow_2),
                axis=1,
            )
            + np.diff(
                Ca_div_A32 * Gamma * (-k[1] * pres_1 - k[2] * pres_2),
                axis=1,
            )
        )

        true_Ke[0, 0, :] = -Ge[0, 3, :] * Fe[0, 0, :] + Ge[0, 1, :] * Fe[0, 2, :]
        true_Ke[0, 1, :] = -Ge[0, 2, :] * Fe[0, 0, :] + Ge[0, 0, :] * Fe[0, 2, :]
        true_Ke[0, 2, :] = -Ge[0, 3, :] * Fe[0, 1, :] + Ge[0, 1, :] * Fe[0, 3, :]
        true_Ke[0, 3, :] = -Ge[0, 2, :] * Fe[0, 1, :] + Ge[0, 0, :] * Fe[0, 3, :]
        true_Ke /= Ge[0, 0, :] * Ge[0, 3, :] - Ge[0, 1, :] * Ge[0, 2, :]

        true_fe[0, 0, :] = -Ge[0, 3, :] * he[0, 0, :] + Ge[0, 1, :] * he[0, 1, :]
        true_fe[0, 1, :] = -Ge[0, 2, :] * he[0, 0, :] + Ge[0, 0, :] * he[0, 1, :]
        true_fe /= Ge[0, 0, :] * Ge[0, 3, :] - Ge[0, 1, :] * Ge[0, 2, :]

        # Reshapes for final output
        true_Ke = true_Ke.reshape(4, 1, no_elements)
        true_fe = true_fe.reshape(2, 1, no_elements)
        true_Keb = true_Ke.flatten("F")
        true_feb = true_fe.flatten("F")
        test_end = time.time()

        # Checks shapes
        assert np.all(Ke.shape == (4, 1, no_elements))
        assert np.all(fe.shape == (2, 1, no_elements))
        assert np.size(Keb) == np.size(Ke)
        assert np.size(feb) == np.size(fe)

        # Checks values
        assert np.all(np.abs(Ke - true_Ke) / true_Ke < tol)
        assert np.all(np.abs(fe - true_fe) / true_fe < tol)
        assert np.all(np.abs(Keb - true_Keb) / true_Keb < tol)
        assert np.all(np.abs(feb - true_feb) / true_feb < tol)

        logger.info(
            "Stiffness matrix testing time:\n"
            f"Solver_Files: {stiff_end - stiff_start}\n"
            f"Test file: {test_end - test_start}\n"
        )


def test_Windkessel_Model():

    no_elements = 20
    tol = 1e-12
    ile = np.arange(3, no_elements, 5)
    ilf = np.arange(4, no_elements, 5)
    ilg = np.arange(0, int(no_elements / 5), 1)

    C1 = np.random.rand(no_elements)
    C2 = np.random.rand(no_elements)
    P1 = np.random.rand(1, 2, no_elements)
    P2 = np.random.rand(1, 2, no_elements)

    k = [1, 2, 3]

    fet = solver.Windkessel_Model(C1, C2, P1, P2, ile, ilf, ilg, k)

    true_fe = np.zeros((1, 2, no_elements))
    true_fe[0, :, ile] = (
        [[1, -1]]
        * C1[ilg][..., None]
        * np.diff(k[1] * P1[0, :, ile] + k[2] * P2[0, :, ile], axis=1)
    )
    true_fe[0, :, ilf] = (
        [[1, -1]]
        * C2[ilg][..., None]
        * np.diff(k[1] * P1[0, :, ilf] + k[2] * P2[0, :, ilf], axis=1)
    )

    true_fe_flat = true_fe.flatten("F")
    assert np.all(
        np.abs(fet - true_fe_flat)[np.nonzero(true_fe_flat)]
        / true_fe_flat[np.nonzero(true_fe_flat)]
        < tol
    )


def test_Arrange():

    max_no_elements = 10
    mat_size = 100
    indexes = np.unique(np.random.randint(0, mat_size, max_no_elements))
    bcw = np.unique(np.random.randint(0, max_no_elements, max_no_elements))
    K = np.random.rand(np.size(indexes))
    K_mat = sparse.csc_matrix((K, (indexes, indexes)), shape=(mat_size, mat_size))

    K_rtn = solver.Arrange(K_mat, bcw)

    K_true = K_mat.toarray()
    K_true = np.delete(K_true, bcw, 0)
    K_true = np.delete(K_true, bcw, 1)
    K_true = sparse.csc_matrix(K_true)

    assert (K_true - K_rtn).nnz == 0


if __name__ == "__main__":

    print("Testing Solver_Files.py ...")
    test_Stiffnex_Matrix()
    test_Windkessel_Model()
    test_Arrange()
    print("Nothing broke. Good work.")
