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
        "data_path" : ["/mnt/veracrypt1/VPD_ADAN56_SIMPLE/"],
        "model_stats_file" : ["data/models/full_network_stats.csv"],
        "model_name" : ["simple_adan56_full_network"],
        "no_patients" : [10],
        "epochs" : [1],
        "hidden_size" : [None],
        "hidden_layers" : [2],
        "learning_rate" : [1e-3],
        "batch_size" : [1024],
    }

    param_tune.batch_train(params, node=ntask, max_nodes=max_task)


if __name__ == "__main__":

    main()
