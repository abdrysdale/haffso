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
from src import Main


def test_main():

    # Gets the FFR values
    FFR, gnode = Main.main()
    ffr1_mean = np.mean(FFR[gnode[0, 0] : gnode[0, 1]])
    ffr2_mean = np.mean(FFR[gnode[1, 0] : gnode[1, 1]])
    ffr3_mean = np.mean(FFR[gnode[2, 0] : gnode[2, 1]])
    ffr4_mean = np.mean(FFR[gnode[3, 0] : gnode[3, 1]])
    ffr5_mean = np.mean(FFR[gnode[4, 0] : gnode[4, 1]])

    # Hard coded correct FFR values
    ffr1_true = 0.7876722380431093
    ffr2_true = 0.7453506556726628
    ffr3_true = 0.6767420790692422
    ffr4_true = 0.6916567134231257
    ffr5_true = 0.7439765058980925

    assert ffr1_true == ffr1_mean
    assert ffr2_true == ffr2_mean
    assert ffr3_true == ffr3_mean
    assert ffr4_true == ffr4_mean
    assert ffr5_true == ffr5_mean


if __name__ == "__main__":

    test_main()
