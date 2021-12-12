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
from src import Vasculature_Mesh
from src import Parameter_Estimations
from src import Solver
from src import cli_debugger

UPDATE_PLOTS = True

# main ADAN56 script
def main():
    """The main bifurcation code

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

    data_dir = "/app/data/bifurcation/"

    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(
        model_param_filename= data_dir + "model_parameters.toml",
        mesh_filename= data_dir + "mesh.csv",
        inflow_filename= None,
        load_names=True,
        scenario="ADAN56",
        wk_model=5,
        load_wk_values=False,
    )
    vessel_names = vasc_mesh.vessel_names

    vasc_mesh.setup()

    Q, P, FFR, t, global_nodes, global_elems = Solver.solver(vasc_mesh)

    return Q, P, FFR, t, global_nodes, global_elems, vessel_names
