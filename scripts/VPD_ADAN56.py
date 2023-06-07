""" Builds a virtual patient database for the ADAN56 network. """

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

    # Sets log level
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG",
        colorize=True,
        backtrace=True,
        diagnose=True,
    )


    # Generates VPD
    vpd_dir = "/data/VPD_ADAN56_physiological_test/"
    model_params_file = os.path.join(vpd_dir, "global_model_params.toml")
    mesh_file = os.path.join(vpd_dir, "global_mesh.xls")
    haffso.VPD.generate_vpd(
            no_patients=8,
            VPD_dir=vpd_dir,
            patient_dirs=False,
            global_model_params_file=model_params_file,
            global_mesh_file=mesh_file,
            inflow_filename=None,
            ntask=ntask,
            max_task=max_task,
            variable_cols=[
                ["Initial radius (cm)", "Initial radius STDEV (cm)"],
                ["Final radius (cm)", "Final radius STDEV (cm)"],
                ["R", "R STDEV"],
                ["C", "C STDEV"],
            ],
            opt_max=10,
    )

if __name__ == "__main__":

    main()
