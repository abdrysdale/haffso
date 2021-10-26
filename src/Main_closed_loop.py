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

# main closed loop script
def main():
    """The main closed loop code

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

    # load_params is disabled to manually load the parameters
    vasc_mesh = Vasculature_Mesh.Vasculature_Mesh(scenario=False)

    # Loads in model parameters
    vasc_mesh.Load_Model_Params_From_TOML(
        filename="data/closed_loop/model_parameters.toml"
    )

    # Loads in mesh
    vasc_mesh.Load_Mesh_From_excel(
        filename="data/closed_loop/mesh.xlsx",  # Filename for the mesh
        load_names=True,  # Loads the vessel names
        load_radius=False,  # Sets to false to load in the vessel area instead of radius
        load_vessel_types=True,  # Loads in additional closed loop params
    )

    # Adds valves
    vasc_mesh.add_valves(
        threshold_length=4,  # Only vessels above threshold_length (cm) will have valves
        valves_per_cm=4,  # How many valves per cm
        omit_valves=[
            165,
            167,
            190,
            192,
            194,
            199,
        ],  # Vessels to be omitted from having valves
    )

    # Gets spacial mesh
    vasc_mesh.spatial_mesh(linear_area=True)

    # Gets temporal mesh
    vasc_mesh.temporal_mesh(load_boundaries=False)

    # Gets nodal mesh
    vasc_mesh.nodal_mesh(load_viscoelasticity=True, load_vessel_types=True)

    # Gets the number of Lagrange multipliers
    vasc_mesh.N_Lagrange()

    # Work around for incorrect MatLab indexing whilst still keeping ADAN56 operational
    # TODO: Fix this.
    vasc_mesh.global_nodes = vasc_mesh.global_nodes - 1
    vasc_mesh.global_elems = vasc_mesh.global_elems - 1

    # Gets the elements for the arterial/venous groups
    vasc_mesh.get_elements_from_vessels()

    # Loads the vessel properties
    vasc_mesh.Load_Vessel_Properties(filename="data/closed_loop/mesh.xlsx", sheet=1)

    # Loads the initial wave speed
    vasc_mesh.Init_Wavespeed()

    ## Gets the micro-circulation positions
    vasc_mesh.get_microcirculation()

    # Gets the coronary resistance and compliance values
    vasc_mesh.get_coronary_values()

    # Vectorises the elements
    vasc_mesh.allelem()
    vasc_mesh.vectorise_wk()

    # Gets the valve positions
    vasc_mesh.get_valve_pos()

    # Gets the heart positions
    vasc_mesh.get_heart_pos()

    # Work around for incorrect MatLab indexing whilst still keeping ADAN56 operational
    # TODO: Fix this.
    vasc_mesh.global_nodes = vasc_mesh.global_nodes + 1
    vasc_mesh.global_elems = vasc_mesh.global_elems + 1

    # Gets the Lagrange multiplier values
    vasc_mesh.lagrange_multipliers()

    # Gets boundary conditions
    vasc_mesh.boundary_conditions()

    # Initialises the system
    vasc_mesh.initialise(mat_pres_file="data/closed_loop/IPressures2.mat")

    # Solves the system
    # Q, P, FFR, t, global_nodes, global_elems = Solver.solver(vasc_mesh)

    return True


if __name__ == "__main__":

    main()
