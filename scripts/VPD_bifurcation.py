"""Builds a virtual patient database for the ADAN56 network.""" # pylint: disable=invalid-name

#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
import numpy as np
from loguru import logger
import click

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
import haffso

@click.command()
@click.option("-n", "--ntask", default=1, help="Current task number")
@click.option("-m", "--max_task", default=1, help="Max number of tasks.")
def main(ntask, max_task):
    """Main script for generating a virtual patient database"""

    # Sets log level
    logger.remove()
    logger.add(
        sys.stderr,
        level="ERROR",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )


    # Generates VPD
    vpd_dir = "/data/VPD_bifurcation_periodic/"
    model_params_file = os.path.join(vpd_dir, "global_model_params.toml")
    mesh_file = os.path.join(vpd_dir, "global_mesh.xls")
    rng_params = {"rng" : np.random.default_rng().uniform}
    haffso.VPD.generate_vpd(
            no_patients=1000,
            VPD_dir=vpd_dir,
            patient_dirs=False,
            global_model_params_file=model_params_file,
            global_mesh_file=mesh_file,
            inflow_filename=None,
            ntask=ntask,
            max_task=max_task,
            variable_cols=[
                ["Initial radius (cm)", "Initial radius MAX (cm)"],
                ["Final radius (cm)", "Final radius MAX (cm)"],
                ["R", "R MAX"],
                ["C", "C MAX"],
            ],
            rng_params=rng_params,
    )

if __name__ == "__main__":

    main() # pylint: disable=no-value-for-parameter
