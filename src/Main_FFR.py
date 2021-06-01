#! /usr/bin/env python
"""Main FFR code"""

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
import toml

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

UPDATE_PLOTS = False

# main FFR code
def main():
    """The main FFR code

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
        * @todo Split function into three functions (setup, solver and main). @tl @eh
        * @todo Use a config dictionary to pass network parameters. @tl
        * @todo Condense solver arrays @tl @eh
        * @todo Description of input parameters for different networks.
    """

    # Loads in vessel structure and element lengths and radii.
    (
        Daughter1,
        Daughter2,
        Daughter3,
        Length,
        Vessel_Indexes,
        elem_lengths,
        elem_rads_dict,
    ) = Load_Inputs.Load_FFR_mat_mesh(filename="data/MatInput.mat")

    # Loads in solver parameters.
    (
        dx,
        dt,
        rho,
        mu,
        xi,
        _,
        _,
        _,
        _,
        _,
        max_cycle,
        ncycle,
        tol,
    ) = Load_Inputs.Load_Model_Params_From_TOML(filename="data/user_variables.toml")

    # Loads in flow parameters.
    dt_in, t, inflow, LA_pres, LV_pres = Load_Inputs.Load_FFR_inflow_params(
        filename="data/Input_Variables.mat"
    )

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

    return Q, P, FFR, t, gnode


if __name__ == "__main__":

    # Gets the main solution
    Q, P, FFR, t, gnode = main()

    FFR = FFR[:, 0, 1]

    # to find the FFR in each vessel can use the following lines of code:
    # FFR in vessel 1 is FFR[gnode[0,0]:gnode[0,1]]
    # FFR in vessel 2 is FFR[gnode[1,0]:gnode[1,1]]
    # FFR in each vessel follows a similar pattern

    # for the purposes of testing I have hard codded the following to ensure
    # continuity of FFR across the vessel junction
    ffr1 = FFR[gnode[0, 0] : gnode[0, 1]]
    ffr2 = FFR[gnode[1, 0] : gnode[1, 1]]
    ffr3 = FFR[gnode[2, 0] : gnode[2, 1]]
    ffr4 = FFR[gnode[3, 0] : gnode[3, 1]]
    ffr5 = FFR[gnode[4, 0] : gnode[4, 1]]
    logger.info(
        "FFR completed!\n"
        f"Mean FFR in vessel 1:\t{np.mean(ffr1)}\n"
        f"Mean FFR in vessel 2:\t{np.mean(ffr2)}\n"
        f"Mean FFR in vessel 3:\t{np.mean(ffr3)}\n"
        f"Mean FFR in vessel 4:\t{np.mean(ffr4)}\n"
        f"Mean FFR in vessel 5:\t{np.mean(ffr5)}\n"
    )

    if UPDATE_PLOTS:
        logger.debug("Generating FFR plots...")
        plt.clf()
        plt.plot(ffr1)
        plt.title("Vessel 1 mean pressure")
        plt.ylabel("Pressure (kPa)")
        plt.xlabel("Time")
        plt.savefig("figures/V1_FFR.png")

        plt.clf()
        plt.plot(ffr2)
        plt.title("Vessel 2 mean pressure")
        plt.ylabel("Pressure (kPa)")
        plt.xlabel("Time")
        plt.savefig("figures/V2_FFR.png")

        plt.clf()
        plt.plot(ffr3)
        plt.title("Vessel 3 mean pressure")
        plt.ylabel("Pressure (kPa)")
        plt.xlabel("Time")
        plt.savefig("figures/V3_FFR.png")

        plt.clf()
        plt.plot(ffr4)
        plt.title("Vessel 4 mean pressure")
        plt.ylabel("Pressure (kPa)")
        plt.xlabel("Time")
        plt.savefig("figures/V4_FFR.png")

        plt.clf()
        plt.plot(ffr5)
        plt.title("Vessel 5 mean pressure")
        plt.ylabel("Pressure (kPa)")
        plt.xlabel("Time")
        plt.savefig("figures/V5_FFR.png")

        logger.info("Generating FFR plots... Done!")
