#! /usr/bin/env python

# Python imports
import sys
import os

# Module imports
import numpy as np
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)

from src import Solver_Files as solver

# Tests stiffness matrix
def test_Stiffnex_Matrix():

    logger.critical("Tests not finished yet.")
    assert False


if __name__ == "__main__":

    print("Testing Solver_Files.py ...")
    test_Stiffnex_Matrix()
    print("Nothing broke. Good work.")
