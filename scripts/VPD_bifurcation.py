"""Builds a virtual patient database for the ADAN56 network.""" # pylint: disable=invalid-name

#! /usr/bin/env python

# Python imports
import os
import sys

# Module imports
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
    vpd_dir = "/data/VPD_bifurcation_E_2/"
    haffso.VPD.generate_vpd(
            no_patients=100000,
            VPD_dir=vpd_dir,
            patient_dirs=False,
            global_model_params_file=vpd_dir + "global_model_params.toml",
            global_mesh_file=vpd_dir + "global_mesh.xls",
            inflow_filename=None,
            ntask=ntask,
            max_task=max_task,
            variable_cols=[
                ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                ["Final radius (cm)", "Final radius STDEV (cm)"],
                ["Z", "Z STDEV"],
                ["R", "R STDEV"],
                ["C", "C STDEV"],
            ],
    )

if __name__ == "__main__":

    main() # pylint: disable=no-value-for-parameter
