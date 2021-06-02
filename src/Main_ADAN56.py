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
from loguru import logger

# Debugging
import matplotlib.pyplot as plt

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src import Load_Inputs
from src import Mesh_Creation_Functions as MCF
from src import Parameter_Estimations
from src import Solver_Files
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
        gnode (ndarry) : A Nx2 2D array of the start and end nodes for each vessel, where N is the number of vessels.


    Todo:
        * @todo Use a config dictionary to pass network parameters. @tl
        * @todo Condense solver arrays @tl @eh
        * @todo Description of input parameters for different networks.
    """

    model = Load_Inputs.Model(
        model_param_filename="data/ADAN56/model_parameters.toml",
        mesh_filename="data/ADAN56/mesh.xlsx",
        inflow_filename="data/ADAN56/mesh.xlsx",
        load_names=True,
        scenario="ADAN56",
    )

    # Manually sets model parameters.
    # This is a temporary process before all of setup is made into a class.
    dx = model.dx
    dt = model.dt
    rho = model.rho
    mu = model.mu
    xi = model.xi
    eta = model.eta
    youngs_mod = model.youngs_mod
    pres_sys = model.pres_sys
    pres_ext = model.pres_ext
    pres_out = model.pres_out
    max_cycle = model.max_cycle
    ncycle = model.ncycle
    tol = model.tol
    vessel_names = model.vessel_names

    (
        L,
        Q,
        t,
        P,
        all_H,
        all_I,
        all_J,
        bcw,
        Pm1,
        Pm2,
        Qm1,
        Qm2,
        A,
        Ca,
        nvec,
        k,
        C1,
        C2,
        WKvec,
        ile,
        ilf,
        ilg,
        fLMvecq,
        Alm,
        Kwk,
        KLM,
        inflow,
        bc_cor1,
        bc_cor2,
        bc_cor3,
        LV_pres,
        LA_pres,
        A0,
        p0,
        beta,
        gnode,
        nvecq,
        upw,
        dnw,
        qext,
        pn,
        i,
        Qwkm1,
        Qwk,
    ) = Solver.setup(model)

    Q, P, FFR, t, gnode = Solver.solver(
        LA_pres,
        mu,
        rho,
        max_cycle,
        tol,
        ncycle,
        L,
        Q,
        t,
        P,
        all_H,
        all_I,
        all_J,
        bcw,
        Pm1,
        Pm2,
        Qm1,
        Qm2,
        A,
        Ca,
        nvec,
        k,
        C1,
        C2,
        WKvec,
        ile,
        ilf,
        ilg,
        fLMvecq,
        Alm,
        Kwk,
        KLM,
        inflow,
        bc_cor1,
        bc_cor2,
        bc_cor3,
        LV_pres,
        A0,
        p0,
        beta,
        gnode,
        nvecq,
        upw,
        dnw,
        qext,
        pn,
        i,
        Qwkm1,
        Qwk,
    )

    return Q, P, FFR, t, gnode, vessel_names


if __name__ == "__main__":

    Q, P, FFR, t, gnode, vessel_names = main()

    # to find the FFR in each vessel can use the following lines of code:
    # FFR in vessel 1 is FFR[gnode[0,0]:gnode[0,1]]
    # FFR in vessel 2 is FFR[gnode[1,0]:gnode[1,1]]
    # FFR in each vessel follows a similar pattern

    # Updates the ADAN56 plots.
    fig_dir = "figures/ADAN56/"
    if UPDATE_PLOTS:
        logger.debug("Generating plots...")
        for i in range(gnode.shape[0]):

            midpoint = gnode[i, 0] + int((gnode[i, 1] - gnode[i, 0]) / 2)

            # FFR
            ffr = FFR[gnode[i, 0] : gnode[i, 1], 0, 0]
            plt.clf()
            plt.plot(ffr)
            plt.title(f"{vessel_names[i]} FFR")
            plt.ylabel("FFR")
            plt.xlabel("Position")
            plt.savefig(f"{fig_dir}/ADAN56_FFR_{vessel_names[i]}.png")

            # Flow
            q = Q[midpoint, :, 0]
            plt.clf()
            plt.plot(t, q / 1e3)
            plt.title(f"{vessel_names[i]} Flow")
            plt.ylabel("Flow (m/s)")
            plt.xlabel("Time")
            plt.savefig(f"{fig_dir}/ADAN56_Q_{vessel_names[i]}.png")

            # Pressure
            p = P[midpoint, :, 0]
            plt.clf()
            plt.plot(t, p / 1e3)
            plt.title(f"{vessel_names[i]} Pressure")
            plt.ylabel("Pressure (kPa)")
            plt.xlabel("Time")
            plt.savefig(f"{fig_dir}/ADAN56_P_{vessel_names[i]}.png")
        logger.info("Generating plots... Done!")
