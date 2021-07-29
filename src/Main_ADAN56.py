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

    Q, P, FFR, t, global_nodes, vessel_names = main()

    cycle = 0

    # to find the FFR in each vessel can use the following lines of code:
    # FFR in vessel 1 is FFR[global_nodes[0,0]:global_nodes[0,1]]
    # FFR in vessel 2 is FFR[global_nodes[1,0]:global_nodes[1,1]]
    # FFR in each vessel follows a similar pattern # Updates the ADAN56 plots.
    if UPDATE_PLOTS:
        logger.debug("Generating plots...")
        fig_dir = "figures/ADAN56/"
        for i in tqdm(range(global_nodes.shape[0])):

            midpoint = global_nodes[i, 0] + int(
                (global_nodes[i, 1] - global_nodes[i, 0]) / 2
            )

            # FFR
            ffr = FFR[global_nodes[i, 0] : global_nodes[i, 1], 0]
            plt.clf()
            plt.plot(ffr)
            plt.title(f"{vessel_names[i]} FFR")
            plt.ylabel("FFR")
            plt.xlabel("Position")
            plt.savefig(f"{fig_dir}/ADAN56_FFR_{vessel_names[i]}.png")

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
        logger.info("Generating plots... Done!")
