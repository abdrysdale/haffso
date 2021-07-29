#! /usr/bin/env python
"""Main ETM code"""

# Python imports
import os
import sys
import time

# Module imports
import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.linalg
import matplotlib.pyplot as plt
from loguru import logger
from tqdm import tqdm

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Load_Inputs
from src import Mesh_Creation_Functions as MCF
from src import Parameter_Estimations
from src import Solver

UPDATE_PLOTS = True

# main ADAN56 script
def main():
    """The main ADAN56 code

    For the setup, the following procedures are performed:
    - Loads in spacial mesh.
    - Loads in model parameters.
    - Loads in input parameters (inflow etc.)
    - Interpolates input parameters to create uniform temporal mesh.
    - Interpolates spacial mesh to create uniform spacial mesh.
    - Creates a nodal mesh.
    - Gets the indexes for the parent and daughter vessels along with junction indexes.
    - Sets the initial wave speed for each element.
    - Calculates the flow distribution and (5 elem) Windkessel parameters.
    - Gets the position of the Windkessel models.
    - Vectorises area, length, pressure, flow, upwind and downwind arrays.
    - Calculates radius (from area) and beta.
    - Vectorises the Windkessel parameters into a single array.
    - Calculates the Lagrange multipliers.
    - Sets the initial pressures for arteries and veins.
    - Sets the initial area and compliance.

    Performs the main functions involving the setup of the vasculature and solver parameters,
    followed by performing the ETM solver on the system for flows.

    Returns:

        FFR (ndarry) : A 1D array containing the FFR values at each node.
        global_nodes (ndarry) : A Nx2 2D array of the start and end nodes for each vessel, where N is the number of vessels.


    Todo:
        * @todo Use a config dictionary to pass network parameters. @tl
        * @todo Condense solver arrays @tl @eh
        * @todo Description of input parameters for different networks.
    """

    vasc_mesh = MCF.Vasculature_Mesh(
        model_param_filename="data/ADAN56/model_parameters.toml",
        mesh_filename="data/ADAN56/Adan56.xls",
        inflow_filename="data/ADAN56/mesh.xlsx",
        load_names=True,
        scenario="ADAN56",
        wk_model=3,
        load_wk_values=True,
    )
    vessel_names = vasc_mesh.vessel_names

    vasc_mesh.setup()

    Q, P, FFR, t, global_nodes, global_elems = Solver.solver(vasc_mesh)

    return Q, P, FFR, t, global_nodes, global_elems, vessel_names


if __name__ == "__main__":

    Q, P, FFR, t, global_nodes, global_elems, vessel_names = main()

    # to find the FFR in each vessel can use the following lines of code:
    # FFR in vessel 1 is FFR[global_nodes[0,0]:global_nodes[0,1]]
    # FFR in vessel 2 is FFR[global_nodes[1,0]:global_nodes[1,1]]
    # FFR in each vessel follows a similar pattern # Updates the ADAN56 plots.
    if UPDATE_PLOTS:
        logger.debug("Generating plots...")
        fig_dir = "figures/ADAN56/"

        # Plots vs MATLAB ADAN56 script
        for i in tqdm(range(global_nodes.shape[0])):

            midpoint = global_nodes[i, 0] + int(
                (global_nodes[i, 1] - global_nodes[i, 0]) / 2
            )

            # Flow
            q = Q[midpoint, :]
            plt.clf()
            plt.plot(t, q)
            plt.title(f"{vessel_names[i]} Flow")
            plt.ylabel("Flow (m/s)")
            plt.xlabel("Time")
            plt.savefig(f"{fig_dir}/ADAN56_Q_{vessel_names[i]}.png")

            # Pressure
            p = P[midpoint, :]
            plt.clf()
            plt.plot(t, p)
            plt.title(f"{vessel_names[i]} Pressure")
            plt.ylabel("Pressure (kPa)")
            plt.xlabel("Time")
            plt.savefig(f"{fig_dir}/ADAN56_P_{vessel_names[i]}.png")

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

        logger.info("Generating plots... Done!")
