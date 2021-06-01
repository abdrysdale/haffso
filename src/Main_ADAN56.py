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

    # Loads in solver parameters.
    (
        dx,
        dt,
        rho,
        mu,
        xi,
        eta,
        youngs_mod,
        pres_sys,
        pres_ext,
        pres_out,
        max_cycle,
        ncycle,
        tol,
    ) = Load_Inputs.Load_Model_Params_From_TOML(
        filename="data/ADAN56/model_parameters.toml"
    )

    # Loads in vessel structure and element lengths and radii.
    (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads_dict,
        vessel_names,
    ) = Load_Inputs.Load_Mesh_From_excel(
        filename="data/ADAN56/mesh.xlsx", dx=dx, load_names=True
    )

    # Loads in flow parameters.
    t, inflow = Load_Inputs.Load_Inflow_Params(
        filename="data/ADAN56/mesh.xlsx",
    )
    # Manually sets LA and LV pressure from toml file
    # @todo don't hard code this, pop this in the TOML file.
    LA_pres = np.ones(np.size(inflow)) * pres_sys
    LV_pres = np.ones(np.size(inflow)) * pres_sys

    # Passes arguments in relevant classes for ease of readability.
    vasc_mesh = MCF.Vasculature_Mesh(
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads_dict,
        dx,
        t,
        dt,
        inflow,
        LA_pres,
        LV_pres,
    )
    model_params = Load_Inputs.Model_Parameters(
        rho,
        mu,
        xi,
        max_cycle,
        ncycle,
        tol,
    )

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
    ) = Solver.setup(
        vasc_mesh,
        model_params,
    )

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
