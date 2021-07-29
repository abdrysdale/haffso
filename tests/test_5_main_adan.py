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

    # Reads in the Boileau ADAN56 DCG data
    DCG_P_data = pd.read_csv("data/ADAN56/NumData/DCG_P.csv")
    P_time = DCG_P_data["Time"]
    DCG_Q_data = pd.read_csv("data/ADAN56/NumData/DCG_Q.csv")
    Q_time = DCG_Q_data["Time"]

    DCG_vessel_names = (
        "AorticArchI",
        "ThoAortaIII",
        "AbdomAortaV",
        "RightCCA",
        "RightRenal",
        "RightCommonIliac",
        "RightICA",
        "RightRadial",
        "RightInternalIliac",
        "RightPOstInteross",
        "RightFemoralII",
        "RightAntTibial",
    )
    vessel_indexes = np.array((0, 35, 54, 4, 51, 55, 15, 9, 58, 13, 61, 63))

    logger.debug("Plotting graphs...")
    for i in range(len(DCG_vessel_names)):

        midpoint_p = int(
            global_nodes[vessel_indexes[i], 1] / 2
            + global_nodes[vessel_indexes[i], 0] / 2
        )
        midpoint_q = int(
            global_elems[vessel_indexes[i], 1] / 2
            + global_elems[vessel_indexes[i], 0] / 2
        )

        # Pressure
        plt.plot(P_time, DCG_P_data[DCG_vessel_names[i]].to_numpy(), label="DCG")
        plt.plot(t, P[midpoint_p, :], label="ETM")
        plt.title(f"Pressure at {DCG_vessel_names[i]} midpoint")
        plt.xlabel("Time (s)")
        plt.ylabel("Pressure (kPa)")
        plt.legend()
        plt.savefig(f"figures/ADAN56/ADAN56_vsDCG_P_{DCG_vessel_names[i]}.png")
        plt.clf()

        # Flow
        plt.plot(Q_time, DCG_Q_data[DCG_vessel_names[i]].to_numpy(), label="DCG")
        plt.plot(t, Q[midpoint_q, :], label="ETM")
        plt.title(f"Flow at {DCG_vessel_names[i]} midpoint")
        plt.xlabel("Time (s)")
        plt.ylabel("Flow (m/s)")
        plt.legend()
        plt.savefig(f"figures/ADAN56/ADAN56_vsDCG_Q_{DCG_vessel_names[i]}.png")
        plt.clf()

    logger.info("Graphs for plotted to aid debugging.")

    logger.critical("Main_ADAN56 Test is not finished!")


if __name__ == "__main__":

    logger.debug("Testing main ADAN56 code...")
    test_main()
    logger.info("Main ADAN56 code passed.")
