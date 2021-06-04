#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Main_FFR


def test_main():

    # Percentage tolerance
    tol = 1e-9

    # Gets the FFR values
    Q, P, FFR, t, gnode, vasc_mesh = Main_FFR.main()
    FFR = FFR[:, 0, 1]
    ffr_mean = np.array(
        (
            np.mean(FFR[gnode[0, 0] : gnode[0, 1]]),
            np.mean(FFR[gnode[1, 0] : gnode[1, 1]]),
            np.mean(FFR[gnode[2, 0] : gnode[2, 1]]),
            np.mean(FFR[gnode[3, 0] : gnode[3, 1]]),
            np.mean(FFR[gnode[4, 0] : gnode[4, 1]]),
        )
    )

    # Hard coded initial FFR values
    ffr_init = np.array(
        (
            0.7876722380431093,
            0.7453506556726628,
            0.6767420790692422,
            0.6916567134231257,
            0.7439765058980925,
        )
    )

    # MATLAB values
    ffr_mat = np.array(
        (
            0.787044762306081,
            0.739144432732202,
            0.670601777021982,
            0.685321684960799,
            0.741581870635077,
        )
    )

    percentage_diff = 100 * np.abs((ffr_init - ffr_mean) / ffr_init)
    assert np.all(percentage_diff < tol)


if __name__ == "__main__":

    logger.debug("Testing main FFR code...")
    test_main()
    logger.info("Main FFR code passed.")
