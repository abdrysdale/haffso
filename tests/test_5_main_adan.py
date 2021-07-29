#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Main_ADAN56


def test_main():

    # Percentage tolerance
    tol = 1e-9

    # Gets the Q, P and FFR values
    Q, P, FFR, t, global_nodes, global_elems, vessel_names = Main_ADAN56.main()


    logger.info("Graphs for plotted to aid debugging.")

if __name__ == "__main__":

    logger.debug("Testing main ADAN56 code...")
    test_main()
    logger.info("Main ADAN56 code passed.")
