#! /usr/bin/env python
"""Scripts to perform parameter tuning""" 

# Python imports
import os
import sys

# Local imports
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_PATH)
from src.neural_net import param_tune

def main():

    params = {
        "epochs" : [100, 200],
        "hidden_size" : [128],
        "hidden_layers" : [1],
    }

    param_tune.batch_train(params)


if __name__ == "__main__":

    main()
