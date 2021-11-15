#! /usr/bin/env python
"""Scripts to perform parameter tuning""" 

# Python imports
import os
import sys

# Module imports
import click
from loguru import logger

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import param_tune

@click.command()
@click.option("-n", "--ntask", default=0, help="Current task number")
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

    params = {
        "data_path" : ["data/ADAN56_1000.hdf5"],
        "epochs" : [10000],
        "hidden_size" : [None],
        "hidden_layers" : [2,4,6,8,10,12,14,16],
        "learning_rate" : [1e-3, 1e-6],
        "batch_size" : [2048],
    }

    param_tune.batch_train(params, node=ntask, max_nodes=max_task)


if __name__ == "__main__":

    main()
